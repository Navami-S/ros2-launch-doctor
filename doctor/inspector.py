from __future__ import annotations

import re
import shlex
import time
from typing import Any, Dict, List, Tuple

from doctor.models import Evidence, TopicInfo
from doctor.sandbox import DockerSandbox

_TOPIC_LINE_RE = re.compile(r"^(/\S+)\s+\[([^\]]+)\]\s*$")
_PUB_COUNT_RE = re.compile(r"Publisher count:\s*(\d+)")
_SUB_COUNT_RE = re.compile(r"Subscription count:\s*(\d+)")
_ENDPOINT_RE = re.compile(r"Endpoint type:\s*(PUBLISHER|SUBSCRIPTION)")
_RELIABILITY_RE = re.compile(r"Reliability:\s*([A-Z_]+)")
_DURABILITY_RE = re.compile(r"Durability:\s*([A-Z_]+)")


def parse_topic_qos_profiles(output: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Parse per-endpoint Reliability/Durability QoS policies from `ros2 topic info -v`."""
    pubs: List[Dict[str, str]] = []
    subs: List[Dict[str, str]] = []
    current_role: str | None = None
    current_qos: Dict[str, str] = {}

    def _flush() -> None:
        nonlocal current_role, current_qos
        if current_role == "PUBLISHER" and current_qos:
            pubs.append(dict(current_qos))
        elif current_role == "SUBSCRIPTION" and current_qos:
            subs.append(dict(current_qos))
        current_role = None
        current_qos = {}

    for line in output.splitlines():
        ep = _ENDPOINT_RE.search(line)
        if ep:
            _flush()
            current_role = ep.group(1)
            continue
        if current_role is None:
            continue
        rel = _RELIABILITY_RE.search(line)
        if rel:
            current_qos["reliability"] = rel.group(1)
            continue
        dur = _DURABILITY_RE.search(line)
        if dur:
            current_qos["durability"] = dur.group(1)
    _flush()
    return pubs, subs


def parse_node_list(output: str) -> List[str]:
    nodes = []
    for line in output.splitlines():
        item = line.strip()
        if item.startswith("/"):
            nodes.append(item)
    return sorted(set(nodes))


def parse_topic_list_with_types(output: str) -> Dict[str, List[str]]:
    topics: Dict[str, List[str]] = {}
    for line in output.splitlines():
        match = _TOPIC_LINE_RE.match(line.strip())
        if not match:
            continue
        name, raw_types = match.group(1), match.group(2)
        types = [t.strip() for t in raw_types.split(",") if t.strip()]
        topics[name] = types
    return topics


def parse_topic_info_verbose(output: str) -> Tuple[int, int]:
    pub_match = _PUB_COUNT_RE.search(output)
    sub_match = _SUB_COUNT_RE.search(output)
    pubs = int(pub_match.group(1)) if pub_match else 0
    subs = int(sub_match.group(1)) if sub_match else 0
    return pubs, subs


def inspect_runtime(
    sandbox: DockerSandbox,
    spec: Dict[str, Any],
    build_ok: bool,
    build_exit_code: int,
    build_output: str,
    launch_ok: bool,
) -> Evidence:
    evidence = Evidence(
        build_ok=build_ok,
        build_exit_code=build_exit_code,
        build_output=build_output,
        launch_ok=launch_ok,
    )
    if not build_ok or not launch_ok:
        evidence.launch_output = sandbox.read_launch_log()
        return evidence

    startup_wait_s = float(spec.get("startup_wait_s", 3.0))
    probe_timeout_s = float(spec.get("probe_timeout_s", 10.0))
    time.sleep(startup_wait_s)

    node_res = sandbox.exec_ros("ros2 node list --no-daemon", timeout=probe_timeout_s + 5.0)
    if node_res.returncode == 0:
        evidence.nodes = parse_node_list(node_res.stdout)
    else:
        evidence.errors.append(f"ros2 node list failed: {node_res.combined.strip()}")

    topic_res = sandbox.exec_ros("ros2 topic list -t --no-daemon", timeout=probe_timeout_s + 5.0)
    discovered: Dict[str, List[str]] = {}
    if topic_res.returncode == 0:
        discovered = parse_topic_list_with_types(topic_res.stdout)
    else:
        evidence.errors.append(f"ros2 topic list failed: {topic_res.combined.strip()}")

    expected_topic_specs = spec.get("expected_topics", [])
    topic_names = set(discovered.keys())
    for item in expected_topic_specs:
        topic_names.add(str(item["name"]))

    for topic in sorted(topic_names):
        if topic in ("/rosout", "/parameter_events"):
            continue
        info_res = sandbox.exec_ros(
            f"ros2 topic info {shlex.quote(topic)} -v --no-daemon",
            timeout=probe_timeout_s + 5.0,
        )
        raw_info = info_res.combined.strip()
        pubs, subs = parse_topic_info_verbose(raw_info) if info_res.returncode == 0 else (0, 0)
        pub_qos, sub_qos = parse_topic_qos_profiles(raw_info) if info_res.returncode == 0 else ([], [])
        evidence.topics[topic] = TopicInfo(
            name=topic,
            msg_types=discovered.get(topic, []),
            publisher_count=pubs,
            subscription_count=subs,
            raw_info=raw_info,
            publisher_qos=pub_qos,
            subscription_qos=sub_qos,
        )

    for item in expected_topic_specs:
        if not item.get("require_live_message", False):
            continue
        topic = str(item["name"])
        tinfo = evidence.topics.get(topic)
        if tinfo and tinfo.publisher_count >= 1:
            echo_cmd = (
                f"timeout {int(probe_timeout_s)} ros2 topic echo --once --no-daemon {shlex.quote(topic)}"
            )
            echo_res = sandbox.exec_ros(echo_cmd, timeout=probe_timeout_s + 5.0)
            if echo_res.returncode == 0 and echo_res.stdout.strip():
                evidence.echoed_messages[topic] = echo_res.stdout.strip()
            else:
                evidence.errors.append(
                    f"No live message echoed on {topic} within {probe_timeout_s:.0f}s."
                )

    evidence.launch_output = sandbox.read_launch_log()
    return evidence
