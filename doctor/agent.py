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


def describe_intent(spec: dict) -> str:
    """Plain description of intended workspace behaviour derived from spec."""
    lines: List[str] = [
        f"Package `{spec['package']}` launched via `{spec['launch_file']}` must build and run cleanly."
    ]
    nodes = spec.get("expected_nodes", [])
    if nodes:
        lines.append(f"Expected active nodes: {', '.join(str(n) for n in nodes)}.")
    for tspec in spec.get("expected_topics", []):
        parts = [f"topic `{tspec['name']}`"]
        if tspec.get("type"):
            parts.append(f"type `{tspec['type']}`")
        if tspec.get("min_publishers"):
            parts.append(f">= {tspec['min_publishers']} publisher(s)")
        if tspec.get("min_subscribers"):
            parts.append(f">= {tspec['min_subscribers']} subscriber(s)")
        if tspec.get("require_qos_compatible"):
            parts.append("compatible QoS")
        if tspec.get("require_live_message"):
            parts.append("deliver live messages")
        lines.append("Required " + ", ".join(parts) + ".")
    for tf_spec in spec.get("expected_transforms", []):
        lines.append(
            f"Required TF transform: `{tf_spec['parent_frame']}` -> `{tf_spec['child_frame']}`."
        )
    logs = spec.get("expected_log_substrings", [])
    if logs:
        quoted = ", ".join(repr(str(s)) for s in logs)
        lines.append(f"Launch output must include: {quoted}.")
    for req in spec.get("required_source_substrings", []):
        lines.append(
            f"Preserve active code in `{req['file']}` containing: `{req['contains']}`."
        )
    return "\n".join(f"- {line}" for line in lines)


def build_prompt(
    evidence: Evidence,
    checks: List[CheckResult],
    workspace_files: Dict[str, str],
    attempts: List[AttemptRecord],
    intent: str = "",
) -> str:
    sections = []
    if intent:
        sections.extend(["## Intended Behaviour", intent])
    sections.extend(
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
    return "\n\n".join(sections)


def build_baseline_prompt(
    evidence: Evidence,
    workspace_files: Dict[str, str],
    intent: str,
) -> str:
    """Single-shot baseline prompt: intended behaviour + build/launch logs + src/ only.

    No node list, topic/QoS graph, echoed messages, TF probes, or retry history.
    """
    log_block = "\n".join(
        [
            f"build_ok: {evidence.build_ok} (exit {evidence.build_exit_code})",
            "build_output:",
            evidence.build_output or "(empty)",
            "",
            f"launch_ok: {evidence.launch_ok}",
            "launch_output:",
            evidence.launch_output or "(empty)",
        ]
    )
    return "\n\n".join(
        [
            "## Intended Behaviour",
            intent,
            "## Build and Launch Logs",
            log_block,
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
