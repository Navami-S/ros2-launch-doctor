#!/usr/bin/env python3
"""Run evaluation sweeps across all ROS2 Launch Doctor scenarios and modes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from doctor.llm import DEFAULT_MODEL, DEFAULT_TIMEOUT_S, default_model_name
from doctor.loop import DEFAULT_IMAGE, run_doctor
from doctor.models import RunReport

DEFAULT_SCENARIOS = [
    "fixtures/topic_mismatch",
    "fixtures/qos_mismatch",
    "fixtures/missing_dependency",
    "fixtures/bad_tf_frame",
]


def _make_eval_id() -> str:
    return datetime.now(timezone.utc).strftime("eval_%Y%m%dT%H%M%SZ")


def _record_from_report(report: RunReport, repeat_idx: int, artifact_path: Path) -> Dict[str, Any]:
    return {
        "scenario": report.scenario,
        "scenario_name": Path(report.scenario).name,
        "mode": report.mode,
        "repeat": repeat_idx,
        "run_id": report.run_id,
        "model": report.model,
        "llm_timeout_s": report.llm_timeout_s,
        "status": report.status,
        "attempts": len(report.attempts),
        "elapsed_s": report.elapsed_s,
        "baseline_docker_s": report.baseline_docker_s,
        "total_llm_s": report.total_llm_s,
        "total_docker_s": report.total_docker_s,
        "error": report.error,
        "artifact": str(artifact_path),
    }


def _record_from_exception(
    scenario: str,
    mode: str,
    repeat_idx: int,
    model: str,
    llm_timeout_s: float,
    exc: Exception,
) -> Dict[str, Any]:
    return {
        "scenario": scenario,
        "scenario_name": Path(scenario).name,
        "mode": mode,
        "repeat": repeat_idx,
        "run_id": None,
        "model": model,
        "llm_timeout_s": llm_timeout_s,
        "status": "ERROR",
        "attempts": 0,
        "elapsed_s": 0.0,
        "baseline_docker_s": 0.0,
        "total_llm_s": 0.0,
        "total_docker_s": 0.0,
        "error": f"{type(exc).__name__}: {exc}",
        "artifact": None,
    }


def summarize_results(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate per-(scenario, mode) metrics, separating ERRORs from repair outcomes."""
    groups: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (rec["scenario_name"], rec["mode"])
        groups.setdefault(key, []).append(rec)

    summary: List[Dict[str, Any]] = []
    for (scenario_name, mode), items in groups.items():
        fixed = [r for r in items if r["status"] in ("FIXED", "ALREADY_HEALTHY")]
        unresolved = [r for r in items if r["status"] == "UNRESOLVED"]
        errors = [r for r in items if r["status"] == "ERROR"]
        scored = fixed + unresolved
        avg_attempts = (
            round(sum(r["attempts"] for r in scored) / len(scored), 2) if scored else None
        )
        avg_elapsed = (
            round(sum(r["elapsed_s"] for r in scored) / len(scored), 2) if scored else None
        )
        avg_llm = (
            round(sum(r["total_llm_s"] for r in scored) / len(scored), 2) if scored else None
        )
        avg_docker = (
            round(sum(r["total_docker_s"] for r in scored) / len(scored), 2) if scored else None
        )
        summary.append(
            {
                "scenario": scenario_name,
                "mode": mode,
                "total": len(items),
                "passed": len(fixed),
                "unresolved": len(unresolved),
                "errors": len(errors),
                "scored_total": len(scored),
                "avg_attempts": avg_attempts,
                "avg_elapsed_s": avg_elapsed,
                "avg_llm_s": avg_llm,
                "avg_docker_s": avg_docker,
            }
        )
    return summary


def write_summary(eval_dir: Path, metadata: Dict[str, Any], records: List[Dict[str, Any]]) -> Path:
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "summary.json"
    payload = {
        **metadata,
        "runs": records,
        "summary": summarize_results(records),
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary_path


def format_tables(records: List[Dict[str, Any]], summary: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("=== Per-Run Results ===")
    header = (
        f"{'scenario':<20} {'mode':<9} {'#':<2} {'status':<15} "
        f"{'att':<4} {'total_s':>8} {'llm_s':>7} {'docker_s':>8}  note"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in records:
        note = r["error"] if r["status"] == "ERROR" and r.get("error") else ""
        if len(note) > 80:
            note = note[:77] + "..."
        lines.append(
            f"{r['scenario_name']:<20} {r['mode']:<9} {r['repeat']:<2} {r['status']:<15} "
            f"{r['attempts']:<4} {r['elapsed_s']:>8.2f} {r['total_llm_s']:>7.2f} "
            f"{r['total_docker_s']:>8.2f}  {note}"
        )

    lines.append("")
    lines.append("=== Summary (ERRORs separated from repair pass/fail) ===")
    s_header = (
        f"{'scenario':<20} {'mode':<9} {'pass/scored':<11} {'unres':>5} {'ERR':>4} "
        f"{'avg_att':>7} {'avg_s':>7} {'avg_llm':>7} {'avg_doc':>7}"
    )
    lines.append(s_header)
    lines.append("-" * len(s_header))
    for s in summary:
        avg_att = f"{s['avg_attempts']:.2f}" if s["avg_attempts"] is not None else "-"
        avg_s = f"{s['avg_elapsed_s']:.2f}" if s["avg_elapsed_s"] is not None else "-"
        avg_llm = f"{s['avg_llm_s']:.2f}" if s["avg_llm_s"] is not None else "-"
        avg_doc = f"{s['avg_docker_s']:.2f}" if s["avg_docker_s"] is not None else "-"
        pass_scored = f"{s['passed']}/{s['scored_total']}"
        lines.append(
            f"{s['scenario']:<20} {s['mode']:<9} {pass_scored:<11} {s['unresolved']:>5} "
            f"{s['errors']:>4} {avg_att:>7} {avg_s:>7} {avg_llm:>7} {avg_doc:>7}"
        )
    return "\n".join(lines)


def run_eval(
    scenarios: List[str],
    modes: List[str],
    repeats: int,
    runs_dir: Path,
    image: str = DEFAULT_IMAGE,
    model: Optional[str] = None,
    llm_timeout_s: float = DEFAULT_TIMEOUT_S,
    max_retries: int = 3,
    runner: Callable[..., RunReport] = run_doctor,
) -> Path:
    eval_id = _make_eval_id()
    eval_dir = runs_dir / eval_id
    eval_runs_dir = eval_dir / "runs"
    resolved_model = model or default_model_name() or DEFAULT_MODEL

    metadata: Dict[str, Any] = {
        "eval_id": eval_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": resolved_model,
        "llm_timeout_s": llm_timeout_s,
        "max_retries": max_retries,
        "repeats": repeats,
        "modes": list(modes),
        "scenarios": list(scenarios),
        "image": image,
    }
    records: List[Dict[str, Any]] = []
    summary_path = write_summary(eval_dir, metadata, records)

    total = len(scenarios) * len(modes) * repeats
    idx = 0
    for scenario in scenarios:
        for mode in modes:
            for repeat_idx in range(1, repeats + 1):
                idx += 1
                print(
                    f"\n========== [{idx}/{total}] {scenario} | mode={mode} | "
                    f"repeat={repeat_idx}/{repeats} | model={resolved_model} | "
                    f"timeout={llm_timeout_s:.0f}s =========="
                )
                try:
                    report = runner(
                        scenario_dir=Path(scenario),
                        image=image,
                        max_retries=max_retries,
                        runs_dir=eval_runs_dir,
                        model=resolved_model,
                        mode=mode,
                        llm_timeout_s=llm_timeout_s,
                    )
                    artifact = eval_runs_dir / report.run_id / "result.json"
                    rec = _record_from_report(report, repeat_idx, artifact)
                except Exception as exc:
                    print(f"[eval-error] Run raised unexpected exception: {type(exc).__name__}: {exc}")
                    rec = _record_from_exception(
                        scenario, mode, repeat_idx, resolved_model, llm_timeout_s, exc
                    )
                records.append(rec)
                summary_path = write_summary(eval_dir, metadata, records)
                print(
                    f"[eval] Saved {rec['scenario_name']} ({mode} #{repeat_idx}): "
                    f"status={rec['status']} attempts={rec['attempts']} "
                    f"elapsed={rec['elapsed_s']:.2f}s -> {summary_path}"
                )

    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary_path = write_summary(eval_dir, metadata, records)
    summary = summarize_results(records)
    print("\n" + format_tables(records, summary))
    print(f"\n[eval] Full summary saved to {summary_path}")
    return summary_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run ROS2 Launch Doctor evaluation sweep")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIOS,
        help="Scenario directories (default: all 4 fixtures)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("doctor", "baseline"),
        default=["doctor", "baseline"],
        help="Modes to run (default: doctor baseline)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Repeats per (scenario, mode) (default: 3)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Parent directory for eval artifacts (default: runs)",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image name (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model override (default: GEMINI_MODEL env or {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-call LLM timeout in seconds (default: {DEFAULT_TIMEOUT_S:.0f})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max retries for doctor mode (default: 3; baseline is always 1)",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    run_eval(
        scenarios=args.scenarios,
        modes=args.modes,
        repeats=args.repeats,
        runs_dir=args.runs_dir,
        image=args.image,
        model=args.model,
        llm_timeout_s=args.llm_timeout,
        max_retries=args.max_retries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
