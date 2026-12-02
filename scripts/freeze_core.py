"""Core freeze manifest generator & verifier for Batch 6."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "reports" / "core_manifest.json"
FROZEN_DIRS = ("plant", "ingest", "discovery", "twin", "eval")
FROZEN_FILES = ("types.py", "telemetry.py")


def collect_core_files() -> dict[str, str]:
    """Return sorted `{rel_path: sha256_hex}` for every frozen core `.py` file."""
    base = ROOT / "src" / "causaltwin"
    targets: list[Path] = [base / f for f in FROZEN_FILES]
    for sub in FROZEN_DIRS:
        targets.extend(sorted((base / sub).rglob("*.py")))
    out: dict[str, str] = {}
    for p in sorted(targets):
        if not p.exists():
            raise FileNotFoundError(f"Missing expected frozen core file: {p}")
        rel = p.relative_to(ROOT).as_posix()
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def write_manifest() -> int:
    """Compute SHA256 hashes for frozen core files and write `reports/core_manifest.json`."""
    hashes = collect_core_files()
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps({"frozen_paths": hashes, "count": len(hashes)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {MANIFEST_PATH} ({len(hashes)} files).")
    return 0


def verify_manifest() -> int:
    """Verify current frozen core `.py` files match `reports/core_manifest.json`."""
    if not MANIFEST_PATH.exists():
        print(f"FAIL: missing {MANIFEST_PATH}")
        return 1
    expected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("frozen_paths", {})
    actual = collect_core_files()
    mismatches: list[str] = []
    for k in sorted(set(expected) | set(actual)):
        if expected.get(k) != actual.get(k):
            mismatches.append(f"  {k}: expected={expected.get(k)} actual={actual.get(k)}")
    if mismatches:
        print("FAIL: frozen core manifest mismatch:")
        print("\n".join(mismatches))
        return 1
    print(f"PASS: core manifest verified ({len(actual)} files match SHA256).")
    return 0


def main() -> int:
    """CLI supporting write (default) and `--verify`."""
    parser = argparse.ArgumentParser(description="Freeze/verify CausalTwin core files.")
    parser.add_argument("--verify", action="store_true", help="Verify against manifest.")
    args = parser.parse_args()
    return verify_manifest() if args.verify else write_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
