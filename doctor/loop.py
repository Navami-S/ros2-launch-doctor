from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Optional

from doctor.agent import (
    SYSTEM_INSTRUCTION,
    build_baseline_prompt,
    build_prompt,
    describe_intent,
)
from doctor.inspector import inspect_runtime
from doctor.llm import DEFAULT_TIMEOUT_S, GeminiClient, default_model_name
from doctor.models import AttemptRecord, Evidence, RunReport
from doctor.sandbox import DockerSandbox, PatchValidationError, TempWorkspace
from doctor.verifier import load_expect_spec, verify

DEFAULT_IMAGE = "ros2-launch-doctor:humble"


def _make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _print_checks(checks) -> None:
    for chk in checks:
        tag = "PASS" if chk.passed else "FAIL"
        print(f"    [{tag}] {chk.name}: {chk.detail}")


def _build_launch_inspect(sandbox: DockerSandbox, spec: dict) -> Evidence:
    build_ok, build_exit, build_out = sandbox.build()
    launch_ok = False
    if build_ok:
        launch_ok = sandbox.start_launch(spec["package"], spec["launch_file"])
    return inspect_runtime(
        sandbox=sandbox,
        spec=spec,
        build_ok=build_ok,
        build_exit_code=build_exit,
        build_output=build_out,
        launch_ok=launch_ok,
    )


def run_doctor(
    scenario_dir: Path,
    image: str = DEFAULT_IMAGE,
    max_retries: int = 3,
    runs_dir: Path = Path("runs"),
    model: Optional[str] = None,
    mode: str = "doctor",
    llm_timeout_s: float = DEFAULT_TIMEOUT_S,
    llm_client: Optional[GeminiClient] = None,
) -> RunReport:
    if mode not in ("doctor", "baseline"):
        raise ValueError(f"Unknown mode: {mode!r} (expected 'doctor' or 'baseline').")
    if mode == "baseline":
        effective_retries = 1
    else:
        if not (1 <= max_retries <= 3):
            raise ValueError("max_retries must be between 1 and 3.")
        effective_retries = max_retries

    start_total = time.monotonic()
    run_id = _make_run_id()
    spec = load_expect_spec(scenario_dir / "expect.yaml")
    intent = describe_intent(spec)
    model_name = model or default_model_name()

    report = RunReport(
        run_id=run_id,
        scenario=str(scenario_dir),
        model=model_name,
        mode=mode,
        llm_timeout_s=llm_timeout_s,
        status="ERROR",
        max_retries=effective_retries,
        elapsed_s=0.0,
    )

    workspace: Optional[TempWorkspace] = None
    sandbox: Optional[DockerSandbox] = None

    try:
        print(f"[run {run_id}] Mode: {mode} | Model: {model_name} | Timeout: {llm_timeout_s:.0f}s | Scenario: {scenario_dir}")
        workspace = TempWorkspace(scenario_dir)
        print(f"[run {run_id}] Temp workspace: {workspace.root}")
        sandbox = DockerSandbox(workspace=workspace, image=image, run_id=run_id)
        sandbox.start()
        print(f"[run {run_id}] Container: {sandbox.container_name} (ROS_DOMAIN_ID={sandbox.domain_id})")

        print("[baseline] Building, launching, and inspecting...")
        t_docker0 = time.monotonic()
        evidence = _build_launch_inspect(sandbox, spec)
        report.baseline_docker_s = round(time.monotonic() - t_docker0, 2)
        report.total_docker_s = report.baseline_docker_s
        result = verify(spec, evidence, workspace_files=workspace.read_files())
        report.baseline_checks = result.checks
        _print_checks(result.checks)

        if result.passed:
            report.status = "ALREADY_HEALTHY"
            print("[verdict] ALREADY_HEALTHY (no patch needed).")
            return report

        client = llm_client or GeminiClient(model=model_name, timeout_s=llm_timeout_s)

        for attempt_idx in range(1, effective_retries + 1):
            t0 = time.monotonic()
            print(f"\n[attempt {attempt_idx}/{effective_retries}] Diagnosing and proposing one patch ({mode})...")
            sandbox.stop_launch()

            if mode == "baseline":
                prompt = build_baseline_prompt(
                    evidence=evidence,
                    workspace_files=workspace.read_files(),
                    intent=intent,
                )
            else:
                prompt = build_prompt(
                    evidence=evidence,
                    checks=result.checks,
                    workspace_files=workspace.read_files(),
                    attempts=report.attempts,
                    intent=intent,
                )
            t_llm0 = time.monotonic()
            try:
                proposal = client.propose_patch(system_instruction=SYSTEM_INSTRUCTION, prompt=prompt)
            finally:
                llm_s = round(time.monotonic() - t_llm0, 2)
                report.total_llm_s = round(report.total_llm_s + llm_s, 2)
            print(f"  Diagnosis: {proposal.diagnosis}")
            usage = getattr(client, "last_usage", None) or {}
            attempts_used = getattr(client, "last_api_attempts", 1)
            extra = f"llm={llm_s:.2f}s, api_attempts={attempts_used}"
            if usage.get("total_thought_tokens") is not None:
                extra += f", thought_tokens={usage['total_thought_tokens']}"
            if usage.get("total_output_tokens") is not None:
                extra += f", out_tokens={usage['total_output_tokens']}"
            print(f"  Target:    {proposal.target_file} ({extra})")

            record = AttemptRecord(
                attempt=attempt_idx,
                diagnosis=proposal.diagnosis,
                patch=proposal,
                llm_s=llm_s,
            )

            try:
                diff = workspace.apply_patch(proposal)
                record.diff = diff
                print("  Patch diff:")
                for line in diff.splitlines():
                    print(f"    {line}")
            except PatchValidationError as exc:
                record.patch_error = str(exc)
                record.verdict = "rollback"
                record.elapsed_s = round(time.monotonic() - t0, 2)
                report.attempts.append(record)
                workspace.rollback()
                print(f"  [ROLLBACK] Invalid patch: {exc}")
                continue

            print(f"[attempt {attempt_idx}/{effective_retries}] Rebuilding, relaunching, and verifying...")
            t_docker = time.monotonic()
            new_evidence = _build_launch_inspect(sandbox, spec)
            docker_s = round(time.monotonic() - t_docker, 2)
            record.docker_s = docker_s
            report.total_docker_s = round(report.total_docker_s + docker_s, 2)
            new_result = verify(spec, new_evidence, workspace_files=workspace.read_files())
            record.build_ok = new_evidence.build_ok
            record.checks = new_result.checks
            record.evidence = new_evidence
            _print_checks(new_result.checks)

            if new_result.passed:
                record.verdict = "keep"
                record.elapsed_s = round(time.monotonic() - t0, 2)
                report.attempts.append(record)
                report.status = "FIXED"
                report.final_diff = diff
                print(
                    f"[verdict] FIXED on attempt {attempt_idx} — patch kept "
                    f"(llm={llm_s:.2f}s, docker={docker_s:.2f}s)."
                )
                return report

            record.verdict = "rollback"
            record.elapsed_s = round(time.monotonic() - t0, 2)
            report.attempts.append(record)
            workspace.rollback()
            evidence = new_evidence
            result = new_result
            print(f"  [ROLLBACK] Verification failed; restored baseline.")

        report.status = "UNRESOLVED"
        print(f"\n[verdict] UNRESOLVED after {effective_retries} attempt(s). Workspace rolled back.")
        return report

    except Exception as exc:
        report.status = "ERROR"
        report.error = f"{type(exc).__name__}: {exc}"
        print(f"\n[error] {report.error}", file=sys.stderr)
        return report

    finally:
        report.elapsed_s = round(time.monotonic() - start_total, 2)
        if sandbox is not None:
            sandbox.cleanup()
        if workspace is not None:
            workspace.cleanup()
        out_path = runs_dir / run_id / "result.json"
        report.save_json(out_path)
        print(f"[artifact] Saved {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ROS2 Launch Doctor CLI")
    parser.add_argument(
        "--scenario",
        type=Path,
        required=True,
        help="Path to scenario directory containing src/ and expect.yaml",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"Docker image name (default: {DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum patch attempts (default: 3, max: 3)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Directory to write run JSON artifacts (default: runs)",
    )
    parser.add_argument(
        "--mode",
        choices=("doctor", "baseline"),
        default="doctor",
        help="Run mode: full 'doctor' loop (up to 3 retries) or single-shot 'baseline' (default: doctor)",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-call LLM timeout in seconds (default: {DEFAULT_TIMEOUT_S:.0f})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model override (default: GEMINI_MODEL env or gemini-3.5-flash-lite)",
    )
    args = parser.parse_args(argv)
    report = run_doctor(
        scenario_dir=args.scenario,
        image=args.image,
        max_retries=args.max_retries,
        runs_dir=args.runs_dir,
        model=args.model,
        mode=args.mode,
        llm_timeout_s=args.llm_timeout,
    )
    return 0 if report.status in ("FIXED", "ALREADY_HEALTHY") else 1


if __name__ == "__main__":
    raise SystemExit(main())
