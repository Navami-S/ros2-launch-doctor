from __future__ import annotations

from typing import Dict, List

from doctor.models import AttemptRecord, CheckResult, Evidence, PatchProposal

SYSTEM_INSTRUCTION = """You are ROS2 Launch Doctor, an expert ROS2 Humble debugging agent.
You will be given runtime evidence from a broken ROS2 workspace, failing verification checks,
the workspace source files under src/, and any previous failed attempts.

Your job:
1. Diagnose the root cause strictly from the evidence and source files.
2. Propose EXACTLY ONE minimal patch to ONE existing file inside src/.
3. Use an exact substring in `search` that appears EXACTLY ONCE in `target_file`,
   and provide the replacement text in `replace`.
4. Never propose edits to test files or files outside src/.
5. Do not repeat a patch that already failed in a previous attempt.
"""


def _format_evidence(evidence: Evidence) -> str:
    topic_lines = []
    for name, info in sorted(evidence.topics.items()):
        topic_lines.append(
            f"- {name} types={info.msg_types} pubs={info.publisher_count} subs={info.subscription_count}"
        )
        if info.raw_info:
            indented = "\n".join(f"  {line}" for line in info.raw_info.splitlines())
            topic_lines.append(indented)
    echo_lines = [f"- {name}: {msg}" for name, msg in sorted(evidence.echoed_messages.items())]
    tf_lines = []
    for key, tfi in sorted(evidence.transforms.items()):
        status = "OK" if tfi.available else f"FAIL ({tfi.error})"
        tf_lines.append(f"- {key}: {status}")
    return "\n".join(
        [
            f"build_ok: {evidence.build_ok} (exit {evidence.build_exit_code})",
            "build_output:",
            evidence.build_output or "(empty)",
            "",
            f"launch_ok: {evidence.launch_ok}",
            "launch_output:",
            evidence.launch_output or "(empty)",
            "",
            f"active_nodes: {evidence.nodes}",
            "topics:",
            "\n".join(topic_lines) if topic_lines else "(none)",
            "echoed_messages:",
            "\n".join(echo_lines) if echo_lines else "(none)",
            "transforms:",
            "\n".join(tf_lines) if tf_lines else "(none)",
            "tf_frames_yaml:",
            evidence.tf_frames_yaml.strip() if evidence.tf_frames_yaml else "(none)",
            "probe_errors:",
            "\n".join(f"- {e}" for e in evidence.errors) if evidence.errors else "(none)",
        ]
    )


def _format_checks(checks: List[CheckResult]) -> str:
    lines = []
    for chk in checks:
        status = "PASS" if chk.passed else "FAIL"
        lines.append(f"- [{status}] {chk.name}: {chk.detail}")
    return "\n".join(lines)


def _format_history(attempts: List[AttemptRecord]) -> str:
    if not attempts:
        return "(none)"
    blocks = []
    for att in attempts:
        lines = [f"Attempt {att.attempt} (verdict={att.verdict}):"]
        if att.diagnosis:
            lines.append(f"  diagnosis: {att.diagnosis}")
        if att.patch_error:
            lines.append(f"  patch_error: {att.patch_error}")
        if att.diff:
            lines.append(f"  diff:\n{att.diff}")
        failed = [c for c in att.checks if not c.passed]
        if failed:
            lines.append("  failed_checks:")
            for c in failed:
                lines.append(f"    - {c.name}: {c.detail}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _format_files(files: Dict[str, str]) -> str:
    sections = []
    for rel_path, content in sorted(files.items()):
        sections.append(f"=== FILE: {rel_path} ===\n{content}")
    return "\n\n".join(sections)


def build_prompt(
    evidence: Evidence,
    checks: List[CheckResult],
    workspace_files: Dict[str, str],
    attempts: List[AttemptRecord],
) -> str:
    return "\n\n".join(
        [
            "## Runtime Evidence",
            _format_evidence(evidence),
            "## Verification Checks",
            _format_checks(checks),
            "## Previous Failed Attempts",
            _format_history(attempts),
            "## Workspace Source Files (src/)",
            _format_files(workspace_files),
            "Return JSON matching the required schema with exactly one patch.",
        ]
    )


def parse_proposal(payload: dict) -> PatchProposal:
    required = ("diagnosis", "target_file", "search", "replace", "rationale")
    missing = [k for k in required if k not in payload or not isinstance(payload[k], str)]
    if missing:
        raise ValueError(f"LLM response missing or non-string fields: {missing}")
    return PatchProposal(
        diagnosis=payload["diagnosis"].strip(),
        target_file=payload["target_file"].strip(),
        search=payload["search"],
        replace=payload["replace"],
        rationale=payload["rationale"].strip(),
    )
