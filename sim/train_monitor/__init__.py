"""Hybrid MLflow + interactive DST training monitor, lineage tracker, and dst-viewer bridge.

`lineage` and `reporter` use the Python standard library only so training hosts
(Mac, WSL2, or ephemeral Google Colab) need zero extra dependencies to stream
live updates, revision segments, host telemetry, checkpoints, and replays.
"""

from __future__ import annotations

SCHEMA_VERSION = 1
DEFAULT_UI_PORT = 8780
DEFAULT_INGEST_PORT = 8781
DEFAULT_VIEWER_PORT = 8770
DEFAULT_MLFLOW_PORT = 5000
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024  # 256 MiB per uploaded artifact
MAX_GIT_DIFF_BYTES = 256 * 1024         # 256 KiB dirty diff cap
ALLOWED_MODEL_ALIASES = frozenset({"champion", "live-candidate", "archived"})
