"""Export parsed `reports/gate5_full.txt` tables into `data/scoreboard.json`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.service.scoreboard import export_scoreboard_file  # noqa: E402


def main() -> int:
    """CLI entrypoint parsing gate5 text report into JSON scoreboard."""
    parser = argparse.ArgumentParser(description="Export gate5_full.txt to data/scoreboard.json.")
    parser.add_argument("--input", default=str(ROOT / "reports" / "gate5_full.txt"))
    parser.add_argument("--output", default=str(ROOT / "data" / "scoreboard.json"))
    args = parser.parse_args()
    payload = export_scoreboard_file(args.input, args.output)
    print(f"Scoreboard status={payload.status} blocks={len(payload.blocks)} -> {args.output}")
    if payload.reason:
        print(f"Note: {payload.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
