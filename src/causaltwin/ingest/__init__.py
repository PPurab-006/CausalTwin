"""Ingestion, alignment, labeling, and leakage checks for CausalTwin."""

from causaltwin.ingest.grid import TwinFrame, VarMeta, build_frame
from causaltwin.ingest.labels import failure_within
from causaltwin.ingest.leakage import assert_no_lookahead

__all__ = [
    "TwinFrame",
    "VarMeta",
    "assert_no_lookahead",
    "build_frame",
    "failure_within",
]
