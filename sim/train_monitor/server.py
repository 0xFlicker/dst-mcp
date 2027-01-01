"""Two-listener FastAPI hub: private Tailscale Dashboard + dst-viewer proxy & public token-only Ingest."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import defaultdict
from contextlib import asynccontextmanager
import gzip
import hmac
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from typing import Any, Iterable
from urllib.parse import urlparse

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import httpx
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, ConfigDict, Field
import uvicorn

from . import (
    ALLOWED_MODEL_ALIASES,
    DEFAULT_INGEST_PORT,
    DEFAULT_MLFLOW_PORT,
    DEFAULT_UI_PORT,
    DEFAULT_VIEWER_PORT,
    MAX_ARTIFACT_BYTES,
    MAX_GIT_DIFF_BYTES,
)
from .replay_jobs import ReplayJobManager, ViewerProxyManager
from .store import MonitorStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_JSON_INGEST_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap for JSON ingest routes


class _TokenBucket:
    def __init__(self, rate_per_sec: float = 10.0, burst: float = 200.0):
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


class _IngestGuardMiddleware:
    """Pure ASGI pre-auth, rate-limit, and streaming body-size guard (runs BEFORE JSON parsing)."""

    def __init__(self, app, *, expected_token: str, limiter: _TokenBucket):
        self.app = app
        self.expected_token = expected_token
        self.limiter = limiter

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_key = client[0] if client else "unknown"
        if not self.limiter.allow(client_key):
            resp = JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
            await resp(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", ())}
        auth = headers.get("authorization", "")
        if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:].strip(), self.expected_token):
            resp = JSONResponse({"detail": "unauthorized"}, status_code=401)
            await resp(scope, receive, send)
            return

        path = scope.get("path", "")
        is_artifact = path.endswith("/artifact")
        max_bytes = MAX_ARTIFACT_BYTES if is_artifact else MAX_JSON_INGEST_BYTES
        cl = headers.get("content-length")
        if cl is not None:
            if not cl.isdigit() or int(cl) > max_bytes:
                resp = JSONResponse({"detail": "payload too large"}, status_code=413)
                await resp(scope, receive, send)
                return

        if not is_artifact:
            # Pre-read bounded JSON body BEFORE FastAPI parses JSON so chunked/no-Content-Length
            # oversized payloads ALWAYS receive HTTP 413 (never translated to 400).
            buf = bytearray()
            while True:
                msg = await receive()
                if msg.get("type") == "http.disconnect":
                    return
                if msg.get("type") == "http.request":
                    chunk = msg.get("body", b"")
                    if len(buf) + len(chunk) > max_bytes:
                        resp = JSONResponse({"detail": "payload too large"}, status_code=413)
                        await resp(scope, receive, send)
                        return
                    buf.extend(chunk)
                    if not msg.get("more_body", False):
                        break
            delivered = False
            body_bytes = bytes(buf)

            async def _replay_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body_bytes, "more_body": False}
                return {"type": "http.disconnect"}

            await self.app(scope, _replay_receive, send)
            return

        # Binary artifact streaming guard (enforces byte ceiling even without Content-Length).
        seen = 0

        async def _bounded_receive():
            nonlocal seen
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body", b"")
                seen += len(body)
                if seen > max_bytes:
                    raise HTTPException(status_code=413, detail="payload too large")
            return msg

        await self.app(scope, _bounded_receive, send)


class _DashboardSecurityMiddleware:
    """Enforce configured Host allowlist and strict same-origin browser metadata on mutations."""

    def __init__(self, app, *, allowed_hosts: set[str]):
        self.app = app
        self.allowed_hosts = {h.lower() for h in allowed_hosts}

    def _host_allowed(self, host_header: str) -> bool:
        if not host_header:
            return False
        low = host_header.strip().lower()
        if low in self.allowed_hosts:
            return True
        # Match host without port if bare hostname is allowlisted.
        bare = low.split(":", 1)[0]
        return bare in self.allowed_hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", ())}
        host = headers.get("host", "")
        if not self._host_allowed(host):
            resp = JSONResponse({"detail": "unauthorized host"}, status_code=403)
            await resp(scope, receive, send)
            return

        method = scope.get("method", "GET").upper()
        if method in ("POST", "PUT", "PATCH", "DELETE"):
            scheme = scope.get("scheme", "http").lower()
            origin = headers.get("origin")
            sfs = headers.get("sec-fetch-site")
            if sfs is not None and sfs.lower() != "same-origin":
                resp = JSONResponse({"detail": "cross-site mutation blocked"}, status_code=403)
                await resp(scope, receive, send)
                return
            if not origin:
                resp = JSONResponse({"detail": "missing Origin header on mutation"}, status_code=403)
                await resp(scope, receive, send)
                return
            parsed = urlparse(origin)
            if parsed.scheme.lower() != scheme or parsed.netloc.lower() != host.strip().lower():
                resp = JSONResponse({"detail": "origin mismatch"}, status_code=403)
                await resp(scope, receive, send)
                return

        await self.app(scope, receive, send)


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
    register_model: bool = True


class HeartbeatPayload(BaseModel):
    model_config = ConfigDict(extra="allow")
    ts: float | None = None
    segment_id: str | None = Field(default=None, max_length=64)
    hostname: str | None = Field(default=None, max_length=128)
    host_type: str | None = Field(default=None, max_length=32)
    pid: int | None = Field(default=None, ge=0)
    status: str = Field(default="running", min_length=1, max_length=32)
    steps: int | None = Field(default=None, ge=0)
    total_steps: int | None = Field(default=None, ge=0)
    update: int | None = Field(default=None, ge=0)
    samples_per_second: float | None = None
    eta_sec: float | None = None
    ram_used_mib: float | None = None
    ram_total_mib: float | None = None
    worker_count: int | None = Field(default=None, ge=0)
    gpu_name: str | None = Field(default=None, max_length=128)
    gpu_vram_used_mib: float | None = None
    gpu_vram_total_mib: float | None = None
    gpu_util_pct: float | None = None
    gpu_temp_c: float | None = None


class HeartbeatRequest(BaseModel):
    heartbeat: HeartbeatPayload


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


def _raise_ingest_error(exc: Exception) -> None:
    """Map permanent client errors to 4xx while letting transient DB/IO/MLflow errors return 503."""
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, (ValueError, KeyError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, FileNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, MlflowException) and getattr(exc, "error_code", None) == "RESOURCE_DOES_NOT_EXIST":
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    raise HTTPException(status_code=503, detail=f"transient storage error: {exc}") from exc


# ----- Listener 2: Public-Facing Minimal Token-Only Ingest App -----

def create_ingest_app(store: MonitorStore, *, token: str) -> FastAPI:
    """Write-only ingest API intended for Tailscale Funnel (pre-auth, bounded streaming ASGI guard)."""
    if not token or len(token.strip()) < 16:
        raise ValueError("ingest token must be at least 16 non-whitespace characters")
    expected_token = token.strip()
    limiter = _TokenBucket()

    app = FastAPI(title="dst-mcp Training Ingest", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_IngestGuardMiddleware, expected_token=expected_token, limiter=limiter)

    @app.get("/ingest/v1/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "ts": time.time()}

    @app.post("/ingest/v1/runs/upsert")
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
                allow_reserved_tags=False,
            )
        except Exception as exc:
            _raise_ingest_error(exc)

    @app.post("/ingest/v1/runs/{run_id}/segment")
    def ingest_segment(run_id: str, req: SegmentRequest) -> dict[str, Any]:
        seg = dict(req.segment)
        git_diff = seg.pop("git_diff", None)
        if git_diff is not None and not isinstance(git_diff, str):
            raise HTTPException(status_code=400, detail="git_diff must be a string")
        if isinstance(git_diff, str) and len(git_diff.encode("utf-8", errors="replace")) > MAX_GIT_DIFF_BYTES * 2:
            raise HTTPException(status_code=413, detail="git_diff exceeds server limit")
        try:
            return store.record_segment(run_id, seg, git_diff=git_diff)
        except Exception as exc:
            _raise_ingest_error(exc)

    @app.post("/ingest/v1/runs/{run_id}/metrics")
    def ingest_metrics(run_id: str, req: MetricsRequest) -> dict[str, Any]:
        try:
            added = store.record_metrics(run_id, req.rows)
            return {"run_id": run_id, "added": added}
        except Exception as exc:
            _raise_ingest_error(exc)

    @app.post("/ingest/v1/runs/{run_id}/eval")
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
                register_model=req.register_model,
            )
        except Exception as exc:
            _raise_ingest_error(exc)

    @app.post("/ingest/v1/runs/{run_id}/heartbeat")
    def ingest_heartbeat(run_id: str, req: HeartbeatRequest) -> dict[str, Any]:
        try:
            return store.record_heartbeat(run_id, req.heartbeat.model_dump(exclude_none=True))
        except Exception as exc:
            _raise_ingest_error(exc)

    @app.post("/ingest/v1/runs/{run_id}/artifact")
    async def ingest_artifact(
        run_id: str,
        request: Request,
        x_artifact_path: str = Header(..., alias="X-Artifact-Path"),
        x_artifact_meta_b64: str | None = Header(default=None, alias="X-Artifact-Meta-B64"),
    ) -> dict[str, Any]:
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
        except Exception as exc:
            _raise_ingest_error(exc)

    return app


def _scenario_catalog() -> tuple[list[dict[str, Any]], list[str]]:
    from sim.native_train.env import (
        ALL_REAL_LUA_SCENARIOS,
        CAVES_STAGE_A,
        CAVES_STAGE_B,
        OVERWORLD_STAGE_A,
        OVERWORLD_STAGE_B,
        SCENARIOS,
    )

    groups = [
        {"label": f"Overworld Stage A ({len(OVERWORLD_STAGE_A)})", "shard": "overworld", "stage": "stage_a", "scenarios": list(OVERWORLD_STAGE_A)},
        {"label": f"Overworld Stage B ({len(OVERWORLD_STAGE_B)})", "shard": "overworld", "stage": "stage_b", "scenarios": list(OVERWORLD_STAGE_B)},
        {"label": f"Caves Stage A ({len(CAVES_STAGE_A)})", "shard": "caves", "stage": "stage_a", "scenarios": list(CAVES_STAGE_A)},
        {"label": f"Caves Stage B ({len(CAVES_STAGE_B)})", "shard": "caves", "stage": "stage_b", "scenarios": list(CAVES_STAGE_B)},
        {"label": f"Base ({len(SCENARIOS)})", "shard": "all", "stage": "base", "scenarios": [s.name for s in SCENARIOS]},
    ]
    return groups, list(ALL_REAL_LUA_SCENARIOS)


def _accepts_gzip(header: str) -> bool:
    """RFC 9110 Accept-Encoding negotiation for gzip (honors q=0 refusal and wildcard *)."""
    if not header:
        return False
    gzip_q: float | None = None
    star_q: float | None = None
    for part in header.split(","):
        toks = [t.strip() for t in part.strip().split(";") if t.strip()]
        if not toks:
            continue
        coding = toks[0].lower()
        q = 1.0
        valid_q = True
        for param in toks[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    valid_q = False
                    break
        if not valid_q or q < 0.0:
            continue
        if coding == "gzip":
            gzip_q = q
        elif coding == "*":
            star_q = q
    if gzip_q is not None:
        return gzip_q > 0.0
    if star_q is not None:
        return star_q > 0.0
    return False


def _merge_vary(existing: str | None, token: str) -> str:
    if not existing:
        return token
    parts = [p.strip() for p in existing.split(",") if p.strip()]
    if any(p.lower() == token.lower() or p == "*" for p in parts):
        return existing
    return ", ".join([*parts, token])


# ----- Listener 1: Private Tailscale Dashboard + dst-viewer Proxy App -----

def create_ui_app(
    store: MonitorStore,
    viewer_mgr: ViewerProxyManager,
    job_mgr: ReplayJobManager,
    *,
    mlflow_url: str | None = None,
    mlflow_port: int | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> FastAPI:
    """Private dashboard, SSE stream, model promotion, replay jobs, and loopback dst-viewer proxy."""
    hosts = set(allowed_hosts or ("127.0.0.1", "localhost", "testserver"))
    viewer_client_box: dict[str, httpx.AsyncClient | None] = {"client": None}

    def _get_viewer_client() -> httpx.AsyncClient:
        cli = viewer_client_box["client"]
        if cli is None or cli.is_closed:
            cli = httpx.AsyncClient(
                timeout=15.0,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            viewer_client_box["client"] = cli
        return cli

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            cli = viewer_client_box["client"]
            viewer_client_box["client"] = None
            if cli is not None and not cli.is_closed:
                await cli.aclose()

    app = FastAPI(title="dst-mcp Training Monitor", docs_url="/monitor/docs", redoc_url=None, lifespan=_lifespan)
    app.add_middleware(_DashboardSecurityMiddleware, allowed_hosts=hosts)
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
        scenario_groups, scenarios = _scenario_catalog()
        return {
            "mlflow_url": mlflow_url,
            "mlflow_port": mlflow_port,
            "tracking_uri": store.tracking_uri,
            "viewer": viewer_mgr.status(),
            "allowed_aliases": sorted(ALLOWED_MODEL_ALIASES),
            "scenario_groups": scenario_groups,
            "scenarios": scenarios,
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
    # _DashboardSecurityMiddleware has ALREADY validated Host, Origin, and Sec-Fetch-Site.

    async def _proxy_to_viewer(request: Request, upstream_path: str) -> Response:
        if not viewer_mgr.ensure_started():
            raise HTTPException(status_code=503, detail="dst-viewer is unavailable on this host")
        host_hdr = f"127.0.0.1:{viewer_mgr.port}"
        headers = {"Host": host_hdr}
        if request.method == "POST":
            headers["Origin"] = f"http://{host_hdr}"
            headers["Sec-Fetch-Site"] = "same-origin"
            headers["Content-Length"] = "0"
        qs = request.url.query
        url = f"{viewer_mgr.base_url}{upstream_path}" + (f"?{qs}" if qs else "")
        client = _get_viewer_client()
        try:
            upstream = await client.request(request.method, url, headers=headers)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"dst-viewer proxy error: {exc}") from exc
        resp_headers: dict[str, str] = {}
        for h in ("content-type", "cache-control", "content-security-policy", "x-content-type-options", "vary"):
            if h in upstream.headers:
                resp_headers[h] = upstream.headers[h]
        content = upstream.content
        ctype = resp_headers.get("content-type", "").lower()
        compressible = (
            ctype.startswith("application/json")
            or ctype.startswith("text/")
            or "javascript" in ctype
        )
        eligible = (
            request.method == "GET"
            and compressible
            and len(content) >= 1024
            and "content-encoding" not in upstream.headers
        )
        if eligible:
            resp_headers["vary"] = _merge_vary(resp_headers.get("vary"), "Accept-Encoding")
            ae_header = ",".join(request.headers.getlist("accept-encoding"))
            if _accepts_gzip(ae_header):
                content = gzip.compress(content, compresslevel=4)
                resp_headers["content-encoding"] = "gzip"
        return Response(content=content, status_code=upstream.status_code, headers=resp_headers)

    @app.get("/viewer")
    @app.get("/viewer/")
    async def viewer_root(request: Request) -> Response:
        return await _proxy_to_viewer(request, "/")

    @app.api_route("/viewer/{path:path}", methods=["GET", "HEAD", "POST"])
    async def viewer_subpath_proxy(request: Request, path: str) -> Response:
        parts = [p for p in path.split("/") if p]
        if any(p == ".." for p in parts):
            raise HTTPException(status_code=403, detail="invalid viewer path")
        upstream_path = "/" + path.lstrip("/")
        return await _proxy_to_viewer(request, upstream_path)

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


def _strip_host_port(host: str) -> str:
    """Return a normalized bare host suitable for Host header / URL assembly."""
    raw = host.strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[: end + 1] if end != -1 else raw
    if raw.count(":") > 1:
        # Bare IPv6 literal without brackets.
        return f"[{raw}]"
    return raw.split(":", 1)[0]


def _mlflow_host_config(
    allowed_hosts: Iterable[str],
    *,
    ui_host: str,
    mlflow_port: int,
    fallback_hostname: str,
    preferred_hosts: Iterable[str] = (),
) -> tuple[str, str, str]:
    """Build (display_url, --allowed-hosts CSV, --cors-allowed-origins CSV) for mlflow ui."""
    preferred = [_strip_host_port(h) for h in preferred_hosts]
    preferred = [h for h in preferred if h]
    if ui_host in ("0.0.0.0", "::", "[::]"):
        display_host = preferred[0] if preferred else _strip_host_port(fallback_hostname)
    else:
        display_host = _strip_host_port(ui_host)
    bare_hosts = sorted({bh for h in allowed_hosts if (bh := _strip_host_port(h))})
    allowed_csv = ",".join(
        sorted({entry for bh in bare_hosts for entry in (bh, f"{bh}:{mlflow_port}")})
    )
    cors_csv = ",".join(f"http://{bh}:{mlflow_port}" for bh in bare_hosts)
    return f"http://{display_host}:{mlflow_port}", allowed_csv, cors_csv


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local/train_monitor"))
    parser.add_argument("--ui-host", default="127.0.0.1", help="Private UI bind host (Tailscale IP or 127.0.0.1)")
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT)
    parser.add_argument("--allowed-host", action="append", default=[],
                        help="Additional allowed Host header authority (e.g. wsl-cuda-host or wsl-cuda-host:8780)")
    parser.add_argument("--ingest-host", default="127.0.0.1", help="Ingest listener host (exposed via Tailscale Funnel)")
    parser.add_argument("--ingest-port", type=int, default=DEFAULT_INGEST_PORT)
    parser.add_argument("--viewer-port", type=int, default=DEFAULT_VIEWER_PORT)
    parser.add_argument("--assets-dir", type=Path, default=Path(".local/textures"))
    parser.add_argument("--scripts-zip", type=Path, default=Path(".local/scripts.zip"))
    parser.add_argument("--data-dir", type=Path, default=Path(".local/dst_data"))
    parser.add_argument("--val-bank", type=Path, default=Path(".local/combat_arenas/val.bin"))
    parser.add_argument("--guardian-val-bank", type=Path, default=Path(".local/guardian/val.json"),
                        help="Worldgen Guardian validation rooms from map_model.guardian_arenas")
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
        guardian_val_bank=args.guardian_val_bank,
    )

    import socket
    hostname = socket.gethostname()
    allowed_hosts = {"127.0.0.1", "localhost", hostname, args.ui_host, *args.allowed_host}
    if args.ui_host == "0.0.0.0":
        allowed_hosts.discard("0.0.0.0")

    mlflow_proc = None
    mlflow_url = None
    mlflow_port: int | None = None
    if args.start_mlflow:
        mlflow_port = int(args.mlflow_port)
        mlflow_url, mlflow_allowed_hosts, mlflow_cors_origins = _mlflow_host_config(
            allowed_hosts,
            ui_host=args.ui_host,
            mlflow_port=mlflow_port,
            fallback_hostname=hostname,
            preferred_hosts=args.allowed_host,
        )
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
                str(mlflow_port),
                "--allowed-hosts",
                mlflow_allowed_hosts,
                "--cors-allowed-origins",
                mlflow_cors_origins,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    ui_app = create_ui_app(
        store,
        viewer_mgr,
        job_mgr,
        mlflow_url=mlflow_url,
        mlflow_port=mlflow_port,
        allowed_hosts=allowed_hosts,
    )
    ingest_app = create_ingest_app(store, token=token)

    print(
        f"dst-mcp Training Monitor starting:\n"
        f"  Private Dashboard : http://{args.ui_host}:{args.ui_port}/ (allowed hosts: {sorted(allowed_hosts)})\n"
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
