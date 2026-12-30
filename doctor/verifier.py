from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

from doctor.models import CheckResult, Evidence, VerificationResult


def load_expect_spec(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid expect.yaml (expected mapping): {path}")
    for key in ("package", "launch_file"):
        if key not in data:
            raise ValueError(f"Missing required key '{key}' in {path}")
    return data


def _qos_pair_compatible(pub: Dict[str, str], sub: Dict[str, str]) -> bool:
    pub_rel = pub.get("reliability", "UNKNOWN")
    sub_rel = sub.get("reliability", "UNKNOWN")
    if pub_rel == "BEST_EFFORT" and sub_rel == "RELIABLE":
        return False
    pub_dur = pub.get("durability", "UNKNOWN")
    sub_dur = sub.get("durability", "UNKNOWN")
    if pub_dur == "VOLATILE" and sub_dur == "TRANSIENT_LOCAL":
        return False
    return True


def _check_topic_qos(name: str, info) -> CheckResult:
    if not info or not info.publisher_qos or not info.subscription_qos:
        return CheckResult(
            name=f"qos_compatible:{name}",
            passed=False,
            detail=f"{name} missing endpoint QoS profiles to verify compatibility",
        )
    for pub in info.publisher_qos:
        for sub in info.subscription_qos:
            if _qos_pair_compatible(pub, sub):
                return CheckResult(
                    name=f"qos_compatible:{name}",
                    passed=True,
                    detail=(
                        f"{name} compatible QoS "
                        f"pub=({pub.get('reliability', '?')}/{pub.get('durability', '?')}) "
                        f"sub=({sub.get('reliability', '?')}/{sub.get('durability', '?')})"
                    ),
                )
    pairs = [
        f"pub=({p.get('reliability', '?')}/{p.get('durability', '?')}) vs "
        f"sub=({s.get('reliability', '?')}/{s.get('durability', '?')})"
        for p in info.publisher_qos
        for s in info.subscription_qos
    ]
    return CheckResult(
        name=f"qos_compatible:{name}",
        passed=False,
        detail=f"{name} incompatible QoS: {'; '.join(pairs)}",
    )


def _has_active_line(content: str, needle: str) -> bool:
    """True if at least one non-comment line contains `needle`."""
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if needle in stripped:
            return True
    return False


def verify(
    spec: Dict[str, Any],
    evidence: Evidence,
    workspace_files: Dict[str, str] | None = None,
) -> VerificationResult:
    checks: List[CheckResult] = []

    checks.append(
        CheckResult(
            name="build",
            passed=evidence.build_ok,
            detail="colcon build succeeded"
            if evidence.build_ok
            else f"colcon build failed (exit {evidence.build_exit_code})",
        )
    )
    checks.append(
        CheckResult(
            name="launch",
            passed=evidence.launch_ok,
            detail="ros2 launch process started"
            if evidence.launch_ok
            else "ros2 launch failed to start",
        )
    )

    if not evidence.build_ok or not evidence.launch_ok:
        return VerificationResult(passed=False, checks=checks)

    for node in spec.get("expected_nodes", []):
        present = node in evidence.nodes
        checks.append(
            CheckResult(
                name=f"node:{node}",
                passed=present,
                detail=f"{node} running" if present else f"{node} missing (active: {evidence.nodes})",
            )
        )

    for tspec in spec.get("expected_topics", []):
        name = str(tspec["name"])
        info = evidence.topics.get(name)
        exists = info is not None and (info.publisher_count > 0 or info.subscription_count > 0 or bool(info.msg_types))
        checks.append(
            CheckResult(
                name=f"topic_exists:{name}",
                passed=exists,
                detail=f"{name} visible on graph" if exists else f"{name} not found on graph",
            )
        )

        expected_type = tspec.get("type")
        if expected_type:
            types = info.msg_types if info else []
            type_ok = expected_type in types
            checks.append(
                CheckResult(
                    name=f"topic_type:{name}",
                    passed=type_ok,
                    detail=f"{name} type={types}"
                    if type_ok
                    else f"{name} expected type {expected_type}, got {types}",
                )
            )

        min_pubs = int(tspec.get("min_publishers", 0))
        actual_pubs = info.publisher_count if info else 0
        checks.append(
            CheckResult(
                name=f"topic_publishers:{name}",
                passed=actual_pubs >= min_pubs,
                detail=f"{name} publisher_count={actual_pubs} (required >= {min_pubs})",
            )
        )

        min_subs = int(tspec.get("min_subscribers", 0))
        actual_subs = info.subscription_count if info else 0
        checks.append(
            CheckResult(
                name=f"topic_subscribers:{name}",
                passed=actual_subs >= min_subs,
                detail=f"{name} subscription_count={actual_subs} (required >= {min_subs})",
            )
        )

        if tspec.get("require_qos_compatible", False):
            checks.append(_check_topic_qos(name, info))

        if tspec.get("require_live_message", False):
            msg = evidence.echoed_messages.get(name, "").strip()
            checks.append(
                CheckResult(
                    name=f"topic_live_message:{name}",
                    passed=bool(msg),
                    detail=f"received message on {name}"
                    if msg
                    else f"no live message received on {name}",
                )
            )

    for tf_spec in spec.get("expected_transforms", []):
        parent = str(tf_spec["parent_frame"])
        child = str(tf_spec["child_frame"])
        key = f"{parent}->{child}"
        tf_info = evidence.transforms.get(key)
        ok = tf_info is not None and tf_info.available
        detail = (
            f"transform {key} available"
            if ok
            else (
                f"transform {key} unavailable: {tf_info.error}"
                if tf_info and tf_info.error
                else f"transform {key} unavailable"
            )
        )
        checks.append(CheckResult(name=f"transform:{key}", passed=ok, detail=detail))

    for substring in spec.get("expected_log_substrings", []):
        found = substring in evidence.launch_output
        checks.append(
            CheckResult(
                name=f"log_contains:{substring}",
                passed=found,
                detail=f"found '{substring}' in launch log"
                if found
                else f"missing '{substring}' in launch log",
            )
        )

    for req in spec.get("required_source_substrings", []):
        rel_path = str(req["file"])
        needle = str(req["contains"])
        if workspace_files is None:
            checks.append(
                CheckResult(
                    name=f"required_source:{rel_path}",
                    passed=False,
                    detail=f"workspace files unavailable to verify preserved line in {rel_path}",
                )
            )
            continue
        content = workspace_files.get(rel_path, "")
        active = _has_active_line(content, needle)
        checks.append(
            CheckResult(
                name=f"required_source:{rel_path}",
                passed=active,
                detail=f"active required line preserved in {rel_path}"
                if active
                else f"required active line missing or commented out in {rel_path}: {needle}",
            )
        )

    return VerificationResult(passed=all(c.passed for c in checks), checks=checks)
