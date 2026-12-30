from __future__ import annotations

import json
import re
import shlex
import time
from typing import Any, Dict, List, Tuple

from doctor.models import Evidence, TopicInfo, TransformInfo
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


def _probe_transforms(
    sandbox: DockerSandbox,
    expected_transforms: List[Dict[str, Any]],
    timeout_s: float,
) -> Tuple[Dict[str, TransformInfo], str, str]:
    """Probe requested TF transforms and available TF frames via inline rclpy + tf2_ros."""
    pairs = [[str(t["parent_frame"]), str(t["child_frame"])] for t in expected_transforms]
    wait_s = min(max(timeout_s * 0.5, 2.0), 5.0)
    py_code = f"""
import json, time
import rclpy
from rclpy.node import Node
import tf2_ros

pairs = {json.dumps(pairs)}
wait_s = {wait_s}

rclpy.init()
node = Node('doctor_tf_probe')
buf = tf2_ros.Buffer()
listener = tf2_ros.TransformListener(buf, node)
deadline = time.monotonic() + wait_s
results = {{}}
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.1)
    all_ok = True
    for parent, child in pairs:
        key = f"{{parent}}->{{child}}"
        try:
            buf.lookup_transform(parent, child, rclpy.time.Time())
            results[key] = {{"parent_frame": parent, "child_frame": child, "available": True, "error": ""}}
        except Exception as exc:
            all_ok = False
            results[key] = {{"parent_frame": parent, "child_frame": child, "available": False, "error": str(exc)}}
    if all_ok:
        break
frames_yaml = buf.all_frames_as_yaml()
node.destroy_node()
rclpy.shutdown()
print("TF_PROBE_JSON:" + json.dumps({{"results": results, "frames_yaml": frames_yaml}}))
"""
    cmd = f"python3 -c {shlex.quote(py_code)}"
    res = sandbox.exec_ros(cmd, timeout=wait_s + 10.0)
    if res.returncode != 0:
        return {}, "", f"tf2 probe failed: {res.combined.strip()}"
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("TF_PROBE_JSON:"):
            payload = json.loads(line[len("TF_PROBE_JSON:") :])
            transforms = {
                key: TransformInfo(
                    parent_frame=val["parent_frame"],
                    child_frame=val["child_frame"],
                    available=bool(val["available"]),
                    error=str(val.get("error", "")),
                )
                for key, val in payload.get("results", {}).items()
            }
            return transforms, str(payload.get("frames_yaml", "")), ""
    return {}, "", "tf2 probe produced no JSON output"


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

    expected_transforms = spec.get("expected_transforms", [])
    if expected_transforms:
        tf_results, frames_yaml, tf_err = _probe_transforms(
            sandbox, expected_transforms, probe_timeout_s
        )
        evidence.transforms = tf_results
        evidence.tf_frames_yaml = frames_yaml
        if tf_err:
            evidence.errors.append(tf_err)

    evidence.launch_output = sandbox.read_launch_log()
    return evidence
