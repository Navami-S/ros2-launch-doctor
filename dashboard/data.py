"""Read-only loaders for real ROS2 Launch Doctor artifacts under runs/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"

FAULTS = [
    "topic_mismatch",
    "qos_mismatch",
    "missing_dependency",
    "bad_tf_frame",
]

MODES = ["doctor", "baseline"]


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def list_eval_summaries(runs_dir: Path = RUNS_DIR) -> List[Dict[str, Any]]:
    """Return discovered eval summary.json files sorted with eval_flash_lite_r1 first."""
    if not runs_dir.is_dir():
        return []
    found: List[Dict[str, Any]] = []
    for path in sorted(runs_dir.rglob("summary.json")):
        data = _safe_load_json(path)
        if not data or "runs" not in data:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)
        label = (
            f"{rel} — {data.get('model', '?')} "
            f"({len(data.get('runs', []))} runs)"
        )
        found.append({"path": path, "rel_path": rel, "label": label, "data": data})

    def _sort_key(item: Dict[str, Any]) -> tuple[int, str]:
        rel = item["rel_path"]
        if "eval_flash_lite_r3" in rel:
            return (0, rel)
        if "eval_flash_lite_r1" in rel:
            return (1, rel)
        return (2, rel)

    found.sort(key=_sort_key)
    return found


def list_recorded_runs(runs_dir: Path = RUNS_DIR) -> List[Dict[str, Any]]:
    """Return all valid result.json files under runs/, prioritizing eval_flash_lite_r1."""
    if not runs_dir.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(runs_dir.rglob("result.json")):
        data = _safe_load_json(path)
        if not data or "status" not in data or "scenario" not in data:
            continue
        scenario_name = Path(str(data["scenario"])).name
        mode = str(data.get("mode", "doctor"))
        model = str(data.get("model", "unknown"))
        status = str(data.get("status", "UNKNOWN"))
        rel = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)
        source_group = rel.split("/", 2)[1] if rel.startswith("runs/") and rel.count("/") >= 2 else "runs"
        items.append(
            {
                "path": path,
                "rel_path": rel,
                "source_group": source_group,
                "scenario_name": scenario_name,
                "mode": mode,
                "model": model,
                "status": status,
                "run_id": str(data.get("run_id", path.parent.name)),
                "elapsed_s": data.get("elapsed_s"),
                "label": f"[{status}] {scenario_name} | {mode} | {model} | {source_group} ({data.get('run_id', '')})",
                "data": data,
            }
        )

    def _sort_key(item: Dict[str, Any]) -> tuple[int, str, str]:
        sg = item["source_group"]
        if sg == "eval_flash_lite_r3":
            rank = 0
        elif sg == "eval_flash_lite_r1":
            rank = 1
        elif sg == "flash_lite_smoke":
            rank = 2
        else:
            rank = 3
        return (rank, item["scenario_name"], item["run_id"])

    items.sort(key=_sort_key)
    return items


def find_matching_recorded_runs(
    all_runs: List[Dict[str, Any]],
    fault: str,
    mode: str,
) -> List[Dict[str, Any]]:
    return [r for r in all_runs if r["scenario_name"] == fault and r["mode"] == mode]


def build_checks_comparison(report: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build before-vs-after check comparison rows from a result.json dict."""
    before_list = report.get("baseline_checks") or []
    attempts = report.get("attempts") or []
    after_list: List[Dict[str, Any]] = []
    if attempts:
        # Prefer the last attempt that produced verification checks.
        for att in reversed(attempts):
            if att.get("checks"):
                after_list = att["checks"]
                break

    def _index_checks(items: List[Dict[str, Any]]) -> tuple[List[tuple[str, int]], Dict[tuple[str, int], Dict[str, Any]]]:
        counts: Dict[str, int] = {}
        order: List[tuple[str, int]] = []
        mapping: Dict[tuple[str, int], Dict[str, Any]] = {}
        for c in items:
            name = str(c.get("name"))
            occ = counts.get(name, 0)
            counts[name] = occ + 1
            key = (name, occ)
            order.append(key)
            mapping[key] = c
        return order, mapping

    before_order, before_map = _index_checks(before_list)
    after_order, after_map = _index_checks(after_list)
    ordered_keys: List[tuple[str, int]] = []
    for k in before_order:
        if k not in ordered_keys:
            ordered_keys.append(k)
    for k in after_order:
        if k not in ordered_keys:
            ordered_keys.append(k)

    rows: List[Dict[str, str]] = []
    for name, occ in ordered_keys:
        b = before_map.get((name, occ))
        a = after_map.get((name, occ))
        display_name = name if occ == 0 else f"{name} (#{occ + 1})"
        b_status = ("PASS" if b.get("passed") else "FAIL") if b else "-"
        a_status = ("PASS" if a.get("passed") else "FAIL") if a else "-"
        b_detail = str(b.get("detail", "")) if b else ""
        a_detail = str(a.get("detail", "")) if a else ""
        if b and a and (b.get("passed") != a.get("passed")):
            change = "FIXED" if a.get("passed") else "REGRESSED"
        elif a:
            change = "UNCHANGED"
        else:
            change = "-"
        rows.append(
            {
                "Check": display_name,
                "Before": b_status,
                "After": a_status,
                "Change": change,
                "Before Detail": b_detail,
                "After Detail": a_detail,
            }
        )
    return rows


def build_eval_run_rows(summary_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in summary_data.get("runs") or []:
        rows.append(
            {
                "Scenario": r.get("scenario_name", ""),
                "Mode": r.get("mode", ""),
                "Run #": r.get("repeat", ""),
                "Status": r.get("status", ""),
                "Attempts": r.get("attempts", 0),
                "Total (s)": r.get("elapsed_s", 0.0),
                "LLM (s)": r.get("total_llm_s", 0.0),
                "Docker (s)": r.get("total_docker_s", 0.0),
                "Error": r.get("error") or "",
            }
        )
    return rows


def build_eval_summary_rows(summary_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for s in summary_data.get("summary") or []:
        rows.append(
            {
                "Scenario": s.get("scenario", ""),
                "Mode": s.get("mode", ""),
                "Pass / Scored": f"{s.get('passed', 0)}/{s.get('scored_total', 0)}",
                "Unresolved": s.get("unresolved", 0),
                "ERRORs": s.get("errors", 0),
                "Avg Att": s.get("avg_attempts"),
                "Avg Total (s)": s.get("avg_elapsed_s"),
                "Avg LLM (s)": s.get("avg_llm_s"),
                "Avg Docker (s)": s.get("avg_docker_s"),
            }
        )
    return rows


def summarize_steps(report: Dict[str, Any]) -> List[Dict[str, str]]:
    """Derive pipeline step statuses strictly from real result.json fields."""
    baseline_checks = report.get("baseline_checks") or []
    attempts = report.get("attempts") or []
    status = str(report.get("status", "UNKNOWN"))

    def _check_ok(name: str) -> Optional[bool]:
        for c in baseline_checks:
            if c.get("name") == name:
                return bool(c.get("passed"))
        return None

    build_ok = _check_ok("build")
    launch_ok = _check_ok("launch")

    if baseline_checks:
        step1 = "done" if (build_ok and launch_ok) else "fail"
        b_fail = sum(1 for c in baseline_checks if not c.get("passed"))
        if b_fail == 0:
            step2 = "done"
            step2_detail = f"All {len(baseline_checks)} checks passed"
        else:
            noun = "check" if b_fail == 1 else "checks"
            step2 = "warn"
            step2_detail = f"Fault confirmed: {b_fail} {noun} failed"
    else:
        step1 = "pending"
        step2 = "pending"
        step2_detail = "No baseline checks recorded"

    if status == "ALREADY_HEALTHY":
        step3 = "skip"
        step3_detail = "No patch needed"
        step4 = "skip"
        step4_detail = "Skipped"
    elif attempts:
        last = attempts[-1]
        step3 = "fail" if last.get("patch_error") else "done"
        step3_detail = f"{len(attempts)} attempt(s) proposed"
        after_checks = last.get("checks") or []
        if after_checks:
            a_pass = sum(1 for c in after_checks if c.get("passed"))
            step4 = "done" if a_pass == len(after_checks) else "fail"
            step4_detail = f"{a_pass}/{len(after_checks)} checks passed"
        else:
            step4 = "fail" if status == "ERROR" else "pending"
            step4_detail = "No post-patch checks"
    elif status == "ERROR":
        step3 = "fail"
        step3_detail = str(report.get("error") or "API/runtime error")[:80]
        step4 = "pending"
        step4_detail = "Stopped on error"
    else:
        step3 = "pending"
        step3_detail = "Waiting"
        step4 = "pending"
        step4_detail = "Waiting"

    step5_state = "done" if status in ("FIXED", "ALREADY_HEALTHY") else ("fail" if status in ("UNRESOLVED", "ERROR") else "pending")

    return [
        {"title": "1. Build & Launch", "state": step1, "detail": f"docker={report.get('baseline_docker_s', 0.0):.2f}s"},
        {"title": "2. Baseline Verify", "state": step2, "detail": step2_detail},
        {"title": "3. Diagnose & Patch", "state": step3, "detail": step3_detail},
        {"title": "4. Rebuild & Re-verify", "state": step4, "detail": step4_detail},
        {"title": "5. Verdict", "state": step5_state, "detail": status},
    ]
