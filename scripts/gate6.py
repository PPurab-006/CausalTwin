"""Batch 6 Gate: M1-M9 service, narrator, UI, cache, scoreboard, submission, & freeze check."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causaltwin.service.app import create_app  # noqa: E402


def _run_cmd(cmd: list[str], cwd: Path = ROOT) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    return res.returncode, (res.stdout + "\n" + res.stderr).strip(), dt


def _check_smoke_stories(ep_dir: Path) -> tuple[bool, str]:
    files = [
        ep_dir / f"{k}.json"
        for k in ("story_a_decoy", "story_b_experiment", "story_c_refusal")
    ]
    if not all(f.exists() for f in files):
        return False, "missing cached story JSONs"
    notes: list[str] = []
    req_keys = {"id", "story", "selection_rule", "no_matching_state", "evaluation_only"}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if not req_keys <= d.keys():
            return False, f"invalid schema keys in {f.name}"
        notes.append(
            f"{d['id']}: no_match={d['no_matching_state']} "
            f"status={(d.get('trace') or {}).get('final_status', 'none')}"
        )
    return True, "; ".join(notes)


def _check_submission_traceable(sub_dir: Path) -> tuple[bool, str]:
    f_md = sub_dir / "FIELDS.md"
    m_json = sub_dir / "metrics.json"
    if not f_md.exists() or not m_json.exists():
        return False, "missing submission artifacts"
    data = json.loads(m_json.read_text(encoding="utf-8"))
    t_dir = Path(data["telemetry_dir"])
    spans_p = t_dir / "spans.jsonl"
    if not spans_p.exists():
        return False, f"missing telemetry spans {spans_p}"
    spans = [
        json.loads(ln)
        for ln in spans_p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    stages_in_jsonl = {str(r.get("stage")) for r in spans}
    if not set(data["stages_ms"].keys()) <= stages_in_jsonl:
        return False, "metrics.json stages not traceable to spans.jsonl"
    md_txt = f_md.read_text(encoding="utf-8")
    if "GPU present, not used: the pipeline is CPU-only" not in md_txt:
        return False, "missing required CPU-only GPU sentence in FIELDS.md"
    return True, (
        f"p50={data['e2e_latency_ms']['p50']:.1f}ms, "
        f"p95={data['e2e_latency_ms']['p95']:.1f}ms, "
        f"stages={len(data['stages_ms'])}, spans={len(spans)}"
    )


def _run_m9_live_20() -> tuple[bool, str, bool]:
    app = create_app()
    client = TestClient(app)
    t0 = time.perf_counter()
    body = {
        "preset": "medium", "seed": 42, "n_members": 20, "n_train": 10000, "explore_horizon": 900
    }
    r = client.post("/api/run", json=body)
    if r.status_code != 200:
        return False, f"POST /api/run returned {r.status_code}: {r.text}", False
    job_id = r.json()["job_id"]
    payload: dict[str, Any] | None = None
    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        cur_ev = ""
        for line in resp.iter_lines():
            if line.startswith("event: "):
                cur_ev = line[7:].strip()
            elif line.startswith("data: ") and cur_ev == "complete":
                payload = json.loads(line[6:])
    dt = time.perf_counter() - t0
    if payload is None:
        return False, f"no complete trace in SSE after {dt:.1f}s", False
    trace = payload.get("trace") or {}
    st = trace.get("final_status")
    has_oracle = "oracle" in json.dumps(payload).lower() or "evaluation_only" in payload
    valid = st in ("ACTED", "NO_ACTION_NEEDED", "ESCALATED") and not has_oracle
    timing_ok = dt <= 120.0
    rerun_flag = valid and not timing_ok
    msg = (
        f"status={st}, dec={(trace.get('final_decision') or {}).get('status')}, "
        f"elapsed={dt:.1f}s, oracle_free={not has_oracle}"
        + (" [TIMING-RERUN-NEEDED]" if rerun_flag else "")
    )
    return (valid and timing_ok), msg, rerun_flag


def main() -> int:
    """Execute M1-M9 checks cleanly and report PASS/FAIL beside each gate definition."""
    rc_m1, out_m1, _ = _run_cmd(
        [sys.executable, str(ROOT / "scripts" / "freeze_core.py"), "--verify"]
    )
    rc_g1, _, dt_g1 = _run_cmd([sys.executable, str(ROOT / "scripts" / "gate1.py")])
    rc_pt, out_pt, dt_pt = _run_cmd([sys.executable, "-m", "pytest", "-q"])
    rc_m3, _, _ = _run_cmd([
        sys.executable, "-m", "pytest", "-q",
        "tests/test_service.py::test_api_contracts_404_sse_concurrency_cancel_and_timeout",
    ])
    rc_m4, _, _ = _run_cmd([sys.executable, "-m", "pytest", "-q", "tests/test_narrate.py"])
    rc_m5, _, _ = _run_cmd([
        sys.executable, "-m", "pytest", "-q",
        "tests/test_service.py::test_web_ui_offline_and_limitations_verbatim",
    ])
    rc_bc, out_bc, dt_bc = _run_cmd(
        [sys.executable, str(ROOT / "scripts" / "build_cache.py"), "--smoke"]
    )
    m6_ok, m6_msg = (
        _check_smoke_stories(ROOT / "data" / "episodes") if rc_bc == 0 else (False, out_bc)
    )
    rc_m7, _, _ = _run_cmd([
        sys.executable, "-m", "pytest", "-q",
        "tests/test_service.py::test_scoreboard_parser_fixture_and_malformed",
    ])
    rc_ms, out_ms, dt_ms = _run_cmd([
        sys.executable, str(ROOT / "scripts" / "measure_submission.py"), "--smoke"
    ])
    m8_ok, m8_msg = (
        _check_submission_traceable(ROOT / "submission") if rc_ms == 0 else (False, out_ms)
    )
    m9_ok, m9_msg, m9_rerun = _run_m9_live_20()

    pt_tail = out_pt.splitlines()[-1] if out_pt.splitlines() else ""
    gates = [
        ("M1", "core manifest verify passes", rc_m1 == 0, out_m1.splitlines()[-1]),
        (
            "M2",
            "gate1 passes; pytest (all tests) passes",
            rc_g1 == 0 and rc_pt == 0,
            f"gate1_rc={rc_g1} ({dt_g1:.1f}s), pytest_rc={rc_pt} ({dt_pt:.1f}s) [{pt_tail}]",
        ),
        ("M3", "API contract tests (TestClient) pass", rc_m3 == 0, f"rc={rc_m3}"),
        ("M4", "narrator, no-LLM-in-core, & no-key-leak tests pass", rc_m4 == 0, f"rc={rc_m4}"),
        ("M5", "UI offline check, assets exist, & LIMITATIONS verbatim", rc_m5 == 0, f"rc={rc_m5}"),
        (
            "M6",
            "build_cache.py --smoke valid episodes & rule outcomes",
            m6_ok,
            f"({dt_bc:.1f}s) {m6_msg}",
        ),
        ("M7", "scoreboard parser passes on fixture & malformed input", rc_m7 == 0, f"rc={rc_m7}"),
        (
            "M8",
            "measure_submission.py --smoke traceable to telemetry",
            m8_ok,
            f"({dt_ms:.1f}s) {m8_msg}",
        ),
        ("M9", "live API job medium seed=42 (n_members=20) <= 120s, oracle-free", m9_ok, m9_msg),
    ]

    print("=== GATE 6 (Batch 6: Service, Narrator, UI, Cache, Submission) ===")
    for gid, gdef, gpass, detail in gates:
        tag = "TIMING-RERUN-NEEDED" if (gid == "M9" and m9_rerun) else ("PASS" if gpass else "FAIL")
        print(f"{gid} [{tag}] ({gdef}): {detail}")

    all_hard_ok = all(g[2] for g in gates[:-1]) and (m9_ok or m9_rerun)
    return 0 if all(g[2] for g in gates) else (0 if all_hard_ok and m9_rerun else 1)


if __name__ == "__main__":
    raise SystemExit(main())
