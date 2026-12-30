"""Two-listener FastAPI hub: private Tailscale Dashboard + dst-viewer proxy & public token-only Ingest."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict
import hmac
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field
import uvicorn

from . import (
    ALLOWED_MODEL_ALIASES,
    DEFAULT_INGEST_PORT,
    DEFAULT_MLFLOW_PORT,
    DEFAULT_UI_PORT,
    DEFAULT_VIEWER_PORT,
    MAX_ARTIFACT_BYTES,
)
from .replay_jobs import ReplayJobManager, ViewerProxyManager
from .store import MonitorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class _TokenBucket:
    def __init__(self, rate_per_sec: float = 4.0, burst: float = 120.0):
        self.rate = rate_per_sec
        self.burst = burst
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (burst, time.monotonic()))

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets[key]
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True


# ----- Pydantic Schemas -----

class UpsertRunRequest(BaseModel):
    experiment: str = Field(default="default", min_length=1, max_length=128)
    run_key: str = Field(min_length=1, max_length=160)
    run_name: str | None = Field(default=None, max_length=160)
    shard: str | None = Field(default=None, max_length=32)
    stage: str | None = Field(default=None, max_length=32)
    params: dict[str, Any] = Field(default_factory=dict)
    tags: dict[str, Any] = Field(default_factory=dict)


class SegmentRequest(BaseModel):
    segment: dict[str, Any]


class MetricsRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=2000)


class EvalRequest(BaseModel):
    step: int = Field(ge=0)
    update: int | None = None
    report: dict[str, Any]
    behavior_text: str | None = None
    is_best: bool = False
    checkpoint_relpath: str | None = None


class HeartbeatRequest(BaseModel):
    heartbeat: dict[str, Any]


class PromoteAliasRequest(BaseModel):
    version: str = Field(min_length=1, max_length=32)
    alias: str = Field(min_length=1, max_length=32)


class SelectReplayRequest(BaseModel):
    primary_run_id: str
    primary_rel_path: str
    diff_run_id: str | None = None
    diff_rel_path: str | None = None


class RecordReplayRequest(BaseModel):
    run_id: str
    checkpoint: str = "best.pt"
    scenario: str
    seed: int = Field(default=1000000, ge=0)
    max_steps: int = Field(default=675, ge=1, le=5000)
    shard: str | None = None


class DiffReplayRequest(BaseModel):
    primary_run_id: str
    primary_checkpoint: str = "best.pt"
    diff_run_id: str
    diff_checkpoint: str = "best.pt"
    scenario: str
    seed: int = Field(default=1000000, ge=0)
    max_steps: int = Field(default=675, ge=1, le=5000)
    shard: str | None = None


# ----- Listener 2: Public-Facing Minimal Token-Only Ingest App -----

def create_ingest_app(store: MonitorStore, *, token: str) -> FastAPI:
    """Write-only ingest API intended for Tailscale Funnel (strictly bearer-token gated)."""
    if not token or len(token.strip()) < 16:
        raise ValueError("ingest token must be at least 16 non-whitespace characters")
    expected_token = token.strip()
    limiter = _TokenBucket()

    app = FastAPI(title="dst-mcp Training Ingest", docs_url=None, redoc_url=None, openapi_url=None)

    def _require_auth(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> None:
        client_key = request.client.host if request.client else "unknown"
        if not limiter.allow(client_key):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        supplied = authorization[7:].strip()
        if not hmac.compare_digest(supplied, expected_token):
            raise HTTPException(status_code=401, detail="invalid bearer token")

    @app.get("/ingest/v1/health", dependencies=[Depends(_require_auth)])
    def health() -> dict[str, Any]:
        return {"ok": True, "ts": time.time()}

    @app.post("/ingest/v1/runs/upsert", dependencies=[Depends(_require_auth)])
    def upsert_run(req: UpsertRunRequest) -> dict[str, Any]:
        try:
            return store.upsert_run(
                experiment=req.experiment,
                run_key=req.run_key,
                run_name=req.run_name,
                shard=req.shard,
                stage=req.stage,
                params=req.params,
                tags=req.tags,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/v1/runs/{run_id}/segment", dependencies=[Depends(_require_auth)])
    def ingest_segment(run_id: str, req: SegmentRequest) -> dict[str, Any]:
        seg = dict(req.segment)
        git_diff = seg.pop("git_diff", None)
        try:
            return store.record_segment(run_id, seg, git_diff=git_diff)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/v1/runs/{run_id}/metrics", dependencies=[Depends(_require_auth)])
    def ingest_metrics(run_id: str, req: MetricsRequest) -> dict[str, Any]:
        try:
            added = store.record_metrics(run_id, req.rows)
            return {"run_id": run_id, "added": added}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/v1/runs/{run_id}/eval", dependencies=[Depends(_require_auth)])
    def ingest_eval(run_id: str, req: EvalRequest) -> dict[str, Any]:
        try:
            return store.record_eval(
                run_id,
                step=req.step,
                update=req.update,
                report=req.report,
                behavior_text=req.behavior_text,
                is_best=req.is_best,
                checkpoint_relpath=req.checkpoint_relpath,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/v1/runs/{run_id}/heartbeat", dependencies=[Depends(_require_auth)])
    def ingest_heartbeat(run_id: str, req: HeartbeatRequest) -> dict[str, Any]:
        try:
            return store.record_heartbeat(run_id, req.heartbeat)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/v1/runs/{run_id}/artifact", dependencies=[Depends(_require_auth)])
    async def ingest_artifact(
        run_id: str,
        request: Request,
        x_artifact_path: str = Header(..., alias="X-Artifact-Path"),
        x_artifact_meta_b64: str | None = Header(default=None, alias="X-Artifact-Meta-B64"),
    ) -> dict[str, Any]:
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_ARTIFACT_BYTES:
            raise HTTPException(status_code=413, detail="artifact exceeds size limit")
        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > MAX_ARTIFACT_BYTES:
                raise HTTPException(status_code=413, detail="artifact exceeds size limit")
            buf.extend(chunk)
        meta: dict[str, Any] = {}
        if x_artifact_meta_b64:
            try:
                meta = json.loads(base64.b64decode(x_artifact_meta_b64).decode("utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"invalid X-Artifact-Meta-B64: {exc}") from exc
        try:
            return store.store_artifact(run_id, x_artifact_path, bytes(buf), metadata=meta)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


# ----- Listener 1: Private Tailscale Dashboard + dst-viewer Proxy App -----

def create_ui_app(
    store: MonitorStore,
    viewer_mgr: ViewerProxyManager,
    job_mgr: ReplayJobManager,
    *,
    mlflow_url: str | None = None,
) -> FastAPI:
    """Private dashboard, SSE stream, model promotion, replay jobs, and loopback dst-viewer proxy."""
    app = FastAPI(title="dst-mcp Training Monitor", docs_url="/monitor/docs", redoc_url=None)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            return HTMLResponse("<h1>dst-mcp Training Monitor UI missing</h1>", status_code=500)
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/monitor/api/info")
    def monitor_info() -> dict[str, Any]:
        return {
            "mlflow_url": mlflow_url,
            "tracking_uri": store.tracking_uri,
            "viewer": viewer_mgr.status(),
            "allowed_aliases": sorted(ALLOWED_MODEL_ALIASES),
        }

    @app.get("/monitor/api/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": store.list_runs(), "ts": time.time()}

    @app.get("/monitor/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        try:
            return store.get_run_detail(run_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/monitor/api/runs/{run_id}/metrics")
    def get_run_metrics(run_id: str) -> dict[str, Any]:
        try:
            return {"run_id": run_id, "rows": store.get_run_metrics(run_id)}
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/monitor/api/runs/{run_id}/evals/{step}")
    def get_eval_report(run_id: str, step: int) -> dict[str, Any]:
        try:
            return store.get_eval_report(run_id, step)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/monitor/api/runs/{run_id}/segments/{segment_idx}/diff")
    def get_segment_diff(run_id: str, segment_idx: int) -> dict[str, Any]:
        try:
            return {"run_id": run_id, "segment_idx": segment_idx, "diff": store.get_segment_diff(run_id, segment_idx)}
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/monitor/api/models")
    def list_models() -> dict[str, Any]:
        return {"models": store.list_models()}

    @app.post("/monitor/api/models/{model_name}/alias")
    def promote_alias(model_name: str, req: PromoteAliasRequest) -> dict[str, Any]:
        try:
            return store.promote_model_alias(model_name, req.version, req.alias)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/monitor/api/replays")
    def list_replays(run_id: str | None = None) -> dict[str, Any]:
        return {"replays": store.list_replays(run_id), "viewer": viewer_mgr.status()}

    @app.post("/monitor/api/replays/select")
    def select_replay(req: SelectReplayRequest) -> dict[str, Any]:
        try:
            return viewer_mgr.stage_and_select(
                store,
                primary_run_id=req.primary_run_id,
                primary_rel_path=req.primary_rel_path,
                diff_run_id=req.diff_run_id,
                diff_rel_path=req.diff_rel_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/monitor/api/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": job_mgr.list_jobs()}

    @app.post("/monitor/api/replays/record")
    def record_replay(req: RecordReplayRequest) -> dict[str, Any]:
        try:
            return job_mgr.submit_record(
                run_id=req.run_id,
                checkpoint_ref=req.checkpoint,
                scenario=req.scenario,
                seed=req.seed,
                max_steps=req.max_steps,
                shard=req.shard,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/monitor/api/replays/diff")
    def diff_replays(req: DiffReplayRequest) -> dict[str, Any]:
        try:
            return job_mgr.submit_diff(
                primary_run_id=req.primary_run_id,
                primary_checkpoint=req.primary_checkpoint,
                diff_run_id=req.diff_run_id,
                diff_checkpoint=req.diff_checkpoint,
                scenario=req.scenario,
                seed=req.seed,
                max_steps=req.max_steps,
                shard=req.shard,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/monitor/api/events")
    async def sse_events(request: Request) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        q = store.subscribe(loop)

        async def _stream():
            try:
                yield f"event: hello\ndata: {json.dumps({'ts': time.time()})}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: {evt['type']}\ndata: {json.dumps(evt['data'])}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                store.unsubscribe(loop, q)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ----- Managed Loopback dst-viewer Reverse Proxy (/viewer, /api/*, /assets/*) -----
    # Preserves dst-viewer's §5.8 loopback & Host-header security contract untouched.

    async def _proxy_to_viewer(request: Request, upstream_path: str) -> Response:
        if not viewer_mgr.ensure_started():
            raise HTTPException(status_code=503, detail="dst-viewer is unavailable on this host")
        host_hdr = f"127.0.0.1:{viewer_mgr.port}"
        headers = {"Host": host_hdr}
        if request.method == "POST":
            # Enforce same-origin on the outer browser request before forwarding to loopback viewer.
            origin = request.headers.get("origin")
            outer_host = request.headers.get("host")
            if origin and outer_host:
                if urlparse(origin).netloc.lower() != outer_host.lower():
                    raise HTTPException(status_code=403, detail="cross-origin POST blocked")
            headers["Origin"] = f"http://{host_hdr}"
            headers["Sec-Fetch-Site"] = "same-origin"
            headers["Content-Length"] = "0"
        qs = request.url.query
        url = f"{viewer_mgr.base_url}{upstream_path}" + (f"?{qs}" if qs else "")
        async with httpx.AsyncClient(timeout=15.0) as client:
            upstream = await client.request(request.method, url, headers=headers)
        resp_headers = {}
        for h in ("content-type", "cache-control"):
            if h in upstream.headers:
                resp_headers[h] = upstream.headers[h]
        return Response(content=upstream.content, status_code=upstream.status_code, headers=resp_headers)

    @app.get("/viewer")
    @app.get("/viewer/")
    async def viewer_root(request: Request) -> Response:
        return await _proxy_to_viewer(request, "/")

    @app.api_route("/api/{path:path}", methods=["GET", "HEAD", "POST"])
    async def viewer_api_proxy(request: Request, path: str) -> Response:
        return await _proxy_to_viewer(request, f"/api/{path}")

    @app.api_route("/assets/{path:path}", methods=["GET", "HEAD"])
    async def viewer_assets_proxy(request: Request, path: str) -> Response:
        return await _proxy_to_viewer(request, f"/assets/{path}")

    return app


def load_or_create_token(token_file: Path) -> str:
    token_file = Path(token_file).expanduser().resolve()
    if token_file.is_file():
        existing = token_file.read_text(encoding="utf-8").strip()
        if len(existing) >= 16:
            return existing
    token_file.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_urlsafe(32)
    fd = os.open(str(token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(tok + "\n")
    return tok


async def _run_dual_servers(
    *,
    ui_app: FastAPI,
    ingest_app: FastAPI,
    ui_host: str,
    ui_port: int,
    ingest_host: str,
    ingest_port: int,
) -> None:
    ui_cfg = uvicorn.Config(ui_app, host=ui_host, port=ui_port, log_level="info")
    ingest_cfg = uvicorn.Config(ingest_app, host=ingest_host, port=ingest_port, log_level="warning")
    ui_srv = uvicorn.Server(ui_cfg)
    ingest_srv = uvicorn.Server(ingest_cfg)
    await asyncio.gather(ui_srv.serve(), ingest_srv.serve())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/train_monitor"))
    parser.add_argument("--ui-host", default="127.0.0.1", help="Private UI bind host (Tailscale IP or 127.0.0.1)")
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT)
    parser.add_argument("--ingest-host", default="127.0.0.1", help="Ingest listener host (exposed via Tailscale Funnel)")
    parser.add_argument("--ingest-port", type=int, default=DEFAULT_INGEST_PORT)
    parser.add_argument("--viewer-port", type=int, default=DEFAULT_VIEWER_PORT)
    parser.add_argument("--assets-dir", type=Path, default=Path(".local/textures"))
    parser.add_argument("--scripts-zip", type=Path, default=Path(".local/scripts.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path(".local/dst_data"))
    parser.add_argument("--val-bank", type=Path, default=Path(".local/combat_arenas/val.bin"))
    parser.add_argument("--token-file", type=Path, default=None)
    parser.add_argument("--mlflow-port", type=int, default=DEFAULT_MLFLOW_PORT)
    parser.add_argument("--start-mlflow", action="store_true", help="Also run MLflow UI on --ui-host:--mlflow-port")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    store = MonitorStore(root)
    token_file = args.token_file or (root / "token")
    token = os.environ.get("DST_TRACKER_TOKEN") or load_or_create_token(token_file)

    viewer_mgr = ViewerProxyManager(
        stage_dir=root / "viewer_stage",
        port=args.viewer_port,
        assets_dir=args.assets_dir if args.assets_dir.is_dir() else None,
    )
    job_mgr = ReplayJobManager(
        store,
        scripts_zip=args.scripts_zip,
        data_dir=args.data_dir if args.data_dir.is_dir() else None,
        val_bank=args.val_bank if args.val_bank.is_file() else None,
    )

    mlflow_proc = None
    mlflow_url = None
    if args.start_mlflow:
        mlflow_url = f"http://{args.ui_host}:{args.mlflow_port}"
        mlflow_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlflow",
                "ui",
                "--backend-store-uri",
                store.tracking_uri,
                "--host",
                args.ui_host,
                "--port",
                str(args.mlflow_port),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    ui_app = create_ui_app(store, viewer_mgr, job_mgr, mlflow_url=mlflow_url)
    ingest_app = create_ingest_app(store, token=token)

    print(
        f"dst-mcp Training Monitor starting:\n"
        f"  Private Dashboard : http://{args.ui_host}:{args.ui_port}/\n"
        f"  Token Ingest API  : http://{args.ingest_host}:{args.ingest_port}/ingest/v1/* (token file: {token_file})\n"
        f"  MLflow SQLite DB  : {store.db_path}",
        flush=True,
    )
    try:
        asyncio.run(
            _run_dual_servers(
                ui_app=ui_app,
                ingest_app=ingest_app,
                ui_host=args.ui_host,
                ui_port=args.ui_port,
                ingest_host=args.ingest_host,
                ingest_port=args.ingest_port,
            )
        )
    finally:
        viewer_mgr.stop()
        job_mgr.shutdown()
        if mlflow_proc is not None and mlflow_proc.poll() is None:
            mlflow_proc.terminate()


if __name__ == "__main__":
    main()
