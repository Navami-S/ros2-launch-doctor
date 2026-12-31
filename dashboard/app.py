"""Single-screen dark Streamlit dashboard for ROS2 Launch Doctor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.data import (
    FAULTS,
    MODES,
    RUNS_DIR,
    build_checks_comparison,
    build_eval_run_rows,
    build_eval_summary_rows,
    find_matching_recorded_runs,
    list_eval_summaries,
    list_recorded_runs,
    summarize_steps,
)

st.set_page_config(
    page_title="ROS2 Launch Doctor",
    layout="wide",
    initial_sidebar_state="expanded",
)

REPLAY_ONLY = os.getenv("REPLAY_ONLY", "").strip() == "1"

MINIMAL_CSS = """
<style>
.stApp { background-color: #0e1117; color: #e6edf3; }
[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
/* Neutral blue Run button so red is reserved strictly for failures */
[data-testid="stSidebar"] button[kind="primary"] {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}
[data-testid="stSidebar"] button[kind="primary"]:hover {
    background-color: #388bfd;
    border-color: #58a6ff;
}
[data-testid="stSidebar"] button[kind="primary"]:disabled {
    background-color: #21262d;
    border-color: #30363d;
    color: #8b949e;
}
.subtitle { color: #8b949e; font-size: 0.98rem; margin: -0.6rem 0 0.9rem 0; }
.verdict-card {
    border-radius: 10px;
    padding: 16px 22px;
    margin: 6px 0 10px 0;
    border: 1px solid #30363d;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.verdict-fixed { background: #0f2d1f; border-color: #2ea043; }
.verdict-unresolved { background: #332018; border-color: #d29922; }
.verdict-error { background: #351419; border-color: #f85149; }
.verdict-idle { background: #161b22; border-color: #30363d; }
.verdict-title { font-size: 1.9rem; font-weight: 700; letter-spacing: 0.04em; margin: 0; }
.verdict-sub { font-size: 0.92rem; color: #b1bac4; margin-top: 4px; }
.source-badge {
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid #8b949e;
    color: #e6edf3;
    letter-spacing: 0.05em;
}
.source-recorded { background: #1f2a44; border-color: #58a6ff; color: #a5d6ff; }
.source-live { background: #123322; border-color: #3fb950; color: #7ee787; }
.step-row { display: flex; gap: 8px; margin-bottom: 12px; }
.step-box {
    flex: 1;
    border-radius: 8px;
    padding: 8px 10px;
    background: #161b22;
    border: 1px solid #30363d;
    font-size: 0.82rem;
}
.step-done { border-color: #2ea043; background: #0f261b; }
.step-warn { border-color: #d29922; background: #2d2212; }
.step-fail { border-color: #f85149; background: #301518; }
.step-active { border-color: #58a6ff; background: #13233a; }
.step-skip { border-color: #484f58; color: #8b949e; }
.step-detail { color: #b1bac4; font-size: 0.75rem; margin-top: 2px; }
</style>
"""
st.markdown(MINIMAL_CSS, unsafe_allow_html=True)


def _render_steps(steps: List[Dict[str, str]]) -> None:
    boxes = []
    for s in steps:
        state = s.get("state", "pending")
        cls = {
            "done": "step-box step-done",
            "warn": "step-box step-warn",
            "fail": "step-box step-fail",
            "active": "step-box step-active",
            "skip": "step-box step-skip",
        }.get(state, "step-box")
        icon = {
            "done": "✓",
            "warn": "!",
            "fail": "✗",
            "active": "●",
            "skip": "–",
        }.get(state, "○")
        boxes.append(
            f'<div class="{cls}"><strong>{icon} {s["title"]}</strong>'
            f'<div class="step-detail">{s["detail"]}</div></div>'
        )
    st.markdown(f'<div class="step-row">{"".join(boxes)}</div>', unsafe_allow_html=True)


def _render_verdict_card(report: Dict[str, Any], is_recorded: bool) -> None:
    status = str(report.get("status", "IDLE")).upper()
    if status in ("FIXED", "ALREADY_HEALTHY"):
        css_cls = "verdict-card verdict-fixed"
    elif status == "UNRESOLVED":
        css_cls = "verdict-card verdict-unresolved"
    elif status == "ERROR":
        css_cls = "verdict-card verdict-error"
    else:
        css_cls = "verdict-card verdict-idle"

    badge_cls = "source-badge source-recorded" if is_recorded else "source-badge source-live"
    badge_txt = "RECORDED REPLAY" if is_recorded else "LIVE RUN"
    scenario_name = Path(str(report.get("scenario", ""))).name
    mode = str(report.get("mode", "doctor"))
    model = str(report.get("model", "unknown"))
    sub = f"{scenario_name} · {mode} · {model}"

    st.markdown(
        f'<div class="{css_cls}">'
        f'<div><div class="verdict-title">{status}</div><div class="verdict-sub">{sub}</div></div>'
        f'<div class="{badge_cls}">{badge_txt}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _execute_live_run(
    fault: str,
    mode: str,
    steps_placeholder: Any,
    log_placeholder: Any,
) -> Optional[Dict[str, Any]]:
    live_dir = RUNS_DIR / "dashboard_live"
    cmd = [
        sys.executable,
        "-m",
        "doctor.loop",
        "--scenario",
        f"fixtures/{fault}",
        "--mode",
        mode,
        "--runs-dir",
        str(live_dir),
    ]
    step_states = [
        {"title": "1. Build & Launch", "state": "active", "detail": "Starting container..."},
        {"title": "2. Baseline Verify", "state": "pending", "detail": "Waiting"},
        {"title": "3. Diagnose & Patch", "state": "pending", "detail": "Waiting"},
        {"title": "4. Rebuild & Re-verify", "state": "pending", "detail": "Waiting"},
        {"title": "5. Verdict", "state": "pending", "detail": "Waiting"},
    ]
    steps_placeholder.empty()
    with steps_placeholder.container():
        _render_steps(step_states)

    collected_lines: List[str] = []
    baseline_fails = 0
    in_baseline = False
    artifact_path: Optional[Path] = None
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        collected_lines.append(line)
        if "[baseline]" in line:
            in_baseline = True
            step_states[0]["state"] = "done"
            step_states[1]["state"] = "active"
            step_states[1]["detail"] = "Checking baseline..."
        elif in_baseline and "[FAIL]" in line:
            baseline_fails += 1
            noun = "check" if baseline_fails == 1 else "checks"
            step_states[1]["state"] = "warn"
            step_states[1]["detail"] = f"Fault confirmed: {baseline_fails} {noun} failed"
        elif "Diagnosing and proposing one patch" in line:
            in_baseline = False
            if step_states[1]["state"] == "active":
                step_states[1]["state"] = "done"
                step_states[1]["detail"] = "All checks passed"
            step_states[2]["state"] = "active"
            step_states[2]["detail"] = line.strip()
        elif "Rebuilding, relaunching, and verifying" in line:
            step_states[2]["state"] = "done"
            step_states[3]["state"] = "active"
            step_states[3]["detail"] = line.strip()
        elif "[verdict]" in line:
            ok = "FIXED" in line or "ALREADY_HEALTHY" in line
            step_states[3]["state"] = "done" if ok else "fail"
            step_states[4]["state"] = "done" if ok else "fail"
            step_states[4]["detail"] = line.replace("[verdict]", "").strip()
        elif "[error]" in line:
            step_states[2]["state"] = "fail"
            step_states[4]["state"] = "fail"
            step_states[4]["detail"] = "ERROR"
        elif "[artifact] Saved " in line:
            rel = line.split("[artifact] Saved ", 1)[1].strip()
            candidate = Path(rel)
            artifact_path = candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

        with steps_placeholder.container():
            _render_steps(step_states)
        log_placeholder.code("\n".join(collected_lines[-40:]), language="text")

    proc.wait()
    st.session_state["live_stdout"] = "\n".join(collected_lines)
    if artifact_path and artifact_path.is_file():
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
        st.session_state["active_report"] = data
        st.session_state["is_recorded"] = False
        st.session_state["artifact_label"] = artifact_path.relative_to(REPO_ROOT).as_posix()
        return data
    return None


def main() -> None:
    st.title("ROS2 Launch Doctor")
    st.markdown(
        '<div class="subtitle">Repairs broken ROS2 launches and verifies every fix at runtime.</div>',
        unsafe_allow_html=True,
    )

    all_runs = list_recorded_runs()
    eval_summaries = list_eval_summaries()
    r3_runs = [r for r in all_runs if r["source_group"] == "eval_flash_lite_r3"]
    replay_pool = r3_runs if r3_runs else all_runs

    with st.sidebar:
        st.header("Controls")
        selected_fault = st.selectbox("Fault", FAULTS, index=0)
        selected_mode = st.selectbox("Mode", MODES, index=0)

        run_clicked = st.button(
            "Run",
            type="primary",
            disabled=REPLAY_ONLY,
            width="stretch",
        )
        if REPLAY_ONLY:
            st.caption(
                "Replay-only mode (`REPLAY_ONLY=1`): live Run is disabled so this "
                "view needs no Docker daemon or API key."
            )

        replay_clicked = st.button("Replay recorded run", width="stretch")

        st.divider()
        matching = find_matching_recorded_runs(replay_pool, selected_fault, selected_mode)
        recorded_choice: Optional[Dict[str, Any]] = None
        if matching:
            labels = [
                f"[{r['status']}] run #{i + 1} · {r['run_id']}"
                for i, r in enumerate(matching)
            ]
            idx = st.selectbox(
                "Recorded run (eval_flash_lite_r3)" if r3_runs else "Recorded run",
                range(len(labels)),
                format_func=lambda i: labels[i],
                index=0,
            )
            recorded_choice = matching[idx]
        else:
            st.caption("No recorded runs for this fault + mode yet.")

        st.caption(
            "Live Run launches Docker + Gemini API (`doctor.loop`). "
            "Replay loads real saved `result.json` files with zero Docker/LLM calls."
        )

    # Initialize default view from eval_flash_lite_r3 (recorded replay).
    if "active_report" not in st.session_state and replay_pool:
        initial = matching[0] if matching else replay_pool[0]
        st.session_state["active_report"] = initial["data"]
        st.session_state["is_recorded"] = True
        st.session_state["artifact_label"] = initial["rel_path"]

    steps_slot = st.empty()
    live_log_slot = st.empty()

    if replay_clicked:
        if recorded_choice is None:
            st.warning(f"No recorded run found for {selected_fault} / {selected_mode}.")
        else:
            rep = recorded_choice["data"]
            real_steps = summarize_steps(rep)
            animated = [dict(s, state="pending") for s in real_steps]
            for i in range(len(real_steps)):
                animated[i]["state"] = "active"
                with steps_slot.container():
                    _render_steps(animated)
                time.sleep(0.2)
                animated[i] = real_steps[i]
                with steps_slot.container():
                    _render_steps(animated)
            st.session_state["active_report"] = rep
            st.session_state["is_recorded"] = True
            st.session_state["artifact_label"] = recorded_choice["rel_path"]
            st.session_state.pop("live_stdout", None)

    if run_clicked and not REPLAY_ONLY:
        _execute_live_run(selected_fault, selected_mode, steps_slot, live_log_slot)

    report: Optional[Dict[str, Any]] = st.session_state.get("active_report")
    is_recorded: bool = bool(st.session_state.get("is_recorded", True))
    artifact_label: str = str(st.session_state.get("artifact_label", ""))

    if report is None:
        st.info("No recorded runs found under `runs/`.")
        return

    with steps_slot.container():
        _render_steps(summarize_steps(report))
    live_log_slot.empty()

    _render_verdict_card(report, is_recorded=is_recorded)

    attempts = report.get("attempts") or []
    max_retries = report.get("max_retries", 1 if report.get("mode") == "baseline" else 3)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Attempts", f"{len(attempts)} / {max_retries}")
    c2.metric("Total Time", f"{report.get('elapsed_s', 0.0):.2f} s")
    c3.metric("LLM Time", f"{report.get('total_llm_s', 0.0):.2f} s")
    c4.metric("Docker Time", f"{report.get('total_docker_s', 0.0):.2f} s")

    with st.expander("Run details", expanded=False):
        st.markdown(
            f"- **Source:** `{'Recorded replay' if is_recorded else 'Live run'}`\n"
            f"- **Run ID:** `{report.get('run_id', '?')}`\n"
            f"- **Scenario:** `{report.get('scenario', '?')}`\n"
            f"- **Mode:** `{report.get('mode', 'doctor')}`\n"
            f"- **Model:** `{report.get('model', 'unknown')}`\n"
            f"- **LLM timeout:** `{report.get('llm_timeout_s', '?')} s`\n"
            f"- **Artifact path:** `{artifact_label}`"
        )
        if report.get("error"):
            st.error(str(report["error"]))

    tab_diff, tab_checks, tab_logs, tab_results = st.tabs(
        ["Diagnosis and diff", "Checks before/after", "Logs", "Results"]
    )

    with tab_diff:
        if report.get("error"):
            st.error(str(report["error"]))
        if not attempts:
            st.info("No patch attempts were recorded for this run.")
        else:
            last_idx = len(attempts) - 1
            for i, att in enumerate(attempts):
                idx = att.get("attempt", i + 1)
                verdict = str(att.get("verdict", "")).upper()
                with st.expander(
                    f"Attempt {idx} — {verdict} (llm={att.get('llm_s', 0.0):.2f}s, docker={att.get('docker_s', 0.0):.2f}s)",
                    expanded=(i == last_idx),
                ):
                    st.markdown(f"**Diagnosis:** {att.get('diagnosis') or '(none)'}")
                    patch = att.get("patch") or {}
                    if patch.get("target_file"):
                        st.markdown(f"**Target file:** `{patch['target_file']}`")
                    if patch.get("rationale"):
                        st.markdown(f"**Rationale:** {patch['rationale']}")
                    if att.get("patch_error"):
                        st.error(f"Patch validation error: {att['patch_error']}")
                    diff_text = att.get("diff") or ""
                    if diff_text:
                        st.code(diff_text, language="diff")
                    else:
                        st.caption("No diff recorded for this attempt.")
            final_diff = report.get("final_diff") or ""
            if final_diff and len(attempts) > 1:
                st.subheader("Final kept diff")
                st.code(final_diff, language="diff")

    with tab_checks:
        rows = build_checks_comparison(report)
        if not rows:
            st.info("No check results recorded.")
        else:
            st.dataframe(rows, width="stretch", hide_index=True)

    with tab_logs:
        if st.session_state.get("live_stdout"):
            with st.expander("Live CLI output", expanded=False):
                st.code(st.session_state["live_stdout"], language="text")
        if attempts:
            att_labels = [
                f"Attempt {a.get('attempt', i + 1)} ({a.get('verdict', '')})"
                for i, a in enumerate(attempts)
            ]
            chosen_idx = len(attempts) - 1
            if len(attempts) > 1:
                chosen_idx = st.selectbox(
                    "Select attempt evidence",
                    range(len(att_labels)),
                    format_func=lambda i: att_labels[i],
                    index=chosen_idx,
                )
            ev = attempts[chosen_idx].get("evidence") or {}
            with st.expander("Build output", expanded=False):
                st.code(ev.get("build_output") or "(empty)", language="text")
            with st.expander("Launch log", expanded=False):
                st.code(ev.get("launch_output") or "(empty)", language="text")
            with st.expander("Graph & probe evidence", expanded=False):
                st.write("**Nodes:**", ev.get("nodes") or [])
                if ev.get("topics"):
                    st.write("**Topics:**", ev["topics"])
                if ev.get("echoed_messages"):
                    st.write("**Echoed messages:**", ev["echoed_messages"])
                if ev.get("transforms"):
                    st.write("**Transforms:**", ev["transforms"])
                if ev.get("tf_frames_yaml"):
                    st.code(ev["tf_frames_yaml"], language="yaml")
                if ev.get("errors"):
                    st.error("\n".join(ev["errors"]))
        else:
            st.info("No attempt runtime logs recorded for this run.")

    with tab_results:
        if not eval_summaries:
            st.info("No `summary.json` files found under `runs/`.")
        else:
            sel_idx = st.selectbox(
                "Evaluation sweep (recorded data, single model per sweep)",
                range(len(eval_summaries)),
                format_func=lambda i: eval_summaries[i]["label"],
                index=0,
            )
            chosen = eval_summaries[sel_idx]
            sdata = chosen["data"]
            st.caption(
                f"Recorded sweep: model=`{sdata.get('model', '?')}` · "
                f"timeout=`{sdata.get('llm_timeout_s', '?')}s` · repeats=`{sdata.get('repeats', '?')}`"
            )
            st.subheader("Summary (pass, attempts, time — ERRORs separated)")
            st.dataframe(build_eval_summary_rows(sdata), width="stretch", hide_index=True)

            run_rows = build_eval_run_rows(sdata)
            with st.expander(f"All {len(run_rows)} runs", expanded=False):
                st.dataframe(run_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
