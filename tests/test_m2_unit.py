from __future__ import annotations

from pathlib import Path

from doctor.agent import SYSTEM_INSTRUCTION, build_prompt
from doctor.inspector import parse_topic_qos_profiles
from doctor.llm import _is_rate_limit_error
from doctor.models import Evidence, TopicInfo
from doctor.verifier import load_expect_spec, verify

QOS_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "qos_mismatch"

SAMPLE_TOPIC_INFO_INCOMPATIBLE = """Type: std_msgs/msg/String

Publisher count: 1

Node name: talker
Node namespace: /
Topic type: std_msgs/msg/String
Endpoint type: PUBLISHER
GID: 01.0f.00.00
QoS profile:
  Reliability: BEST_EFFORT
  History (Depth): UNKNOWN
  Durability: VOLATILE

Subscription count: 1

Node name: listener
Node namespace: /
Topic type: std_msgs/msg/String
Endpoint type: SUBSCRIPTION
GID: 01.0f.00.01
QoS profile:
  Reliability: RELIABLE
  History (Depth): UNKNOWN
  Durability: VOLATILE
"""


def test_system_instruction_omits_expect_yaml() -> None:
    assert "expect.yaml" not in SYSTEM_INSTRUCTION
    assert "files outside src/" in SYSTEM_INSTRUCTION


def test_parse_topic_qos_profiles() -> None:
    pubs, subs = parse_topic_qos_profiles(SAMPLE_TOPIC_INFO_INCOMPATIBLE)
    assert pubs == [{"reliability": "BEST_EFFORT", "durability": "VOLATILE"}]
    assert subs == [{"reliability": "RELIABLE", "durability": "VOLATILE"}]


def test_verifier_detects_qos_mismatch_and_accepts_compatible() -> None:
    spec = load_expect_spec(QOS_FIXTURE / "expect.yaml")
    pub_qos, sub_qos = parse_topic_qos_profiles(SAMPLE_TOPIC_INFO_INCOMPATIBLE)
    broken = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        launch_output="[talker-1] PUBLISHED: hello #0",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo(
                "/chatter",
                ["std_msgs/msg/String"],
                1,
                1,
                SAMPLE_TOPIC_INFO_INCOMPATIBLE,
                pub_qos,
                sub_qos,
            )
        },
        echoed_messages={"/chatter": "data: 'hello #0'"},
    )
    res_broken = verify(spec, broken)
    assert not res_broken.passed
    assert any(c.name == "qos_compatible:/chatter" and not c.passed for c in res_broken.checks)

    compatible = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        launch_output="[talker-1] PUBLISHED: hello #0\n[listener-2] RECEIVED: hello #0",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo(
                "/chatter",
                ["std_msgs/msg/String"],
                1,
                1,
                "",
                [{"reliability": "RELIABLE", "durability": "VOLATILE"}],
                [{"reliability": "RELIABLE", "durability": "VOLATILE"}],
            )
        },
        echoed_messages={"/chatter": "data: 'hello #0'"},
    )
    res_ok = verify(spec, compatible)
    assert res_ok.passed


def test_prompt_includes_topic_raw_info_for_qos_diagnosis() -> None:
    ev = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        topics={
            "/chatter": TopicInfo(
                "/chatter",
                ["std_msgs/msg/String"],
                1,
                1,
                SAMPLE_TOPIC_INFO_INCOMPATIBLE,
            )
        },
    )
    prompt = build_prompt(ev, [], {}, [])
    assert "Reliability: BEST_EFFORT" in prompt
    assert "Reliability: RELIABLE" in prompt


def test_rate_limit_error_detection() -> None:
    assert _is_rate_limit_error(RuntimeError("HTTP 429 RESOURCE_EXHAUSTED"))
    assert _is_rate_limit_error(RuntimeError("Quota exceeded"))
    assert not _is_rate_limit_error(RuntimeError("Connection reset"))


def test_verifier_blocks_deleted_or_commented_required_import() -> None:
    missing_fixture = Path(__file__).resolve().parent.parent / "fixtures" / "missing_dependency"
    spec = load_expect_spec(missing_fixture / "expect.yaml")
    healthy_ev = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        launch_output="[listener-2] RECEIVED: hello #0 [ch=A]",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo("/chatter", ["std_msgs/msg/String"], 1, 1),
        },
        echoed_messages={"/chatter": "data: 'hello #0 [ch=A]'"},
    )

    commented = {
        "src/demo_pkg/demo_pkg/talker.py": (
            "# from demo_pkg.formatting.packet import format_packet\n"
            "msg.data = format_packet(self.count)\n"
        )
    }
    res_commented = verify(spec, healthy_ev, workspace_files=commented)
    assert not res_commented.passed
    assert any(c.name.startswith("required_source:") and not c.passed for c in res_commented.checks)

    deleted = {
        "src/demo_pkg/demo_pkg/talker.py": "msg.data = f'hello #{self.count} [ch=A]'\n"
    }
    res_deleted = verify(spec, healthy_ev, workspace_files=deleted)
    assert not res_deleted.passed

    preserved = {
        "src/demo_pkg/demo_pkg/talker.py": (
            "from demo_pkg.formatting.packet import format_packet\n"
            "msg.data = format_packet(self.count)\n"
        )
    }
    res_ok = verify(spec, healthy_ev, workspace_files=preserved)
    assert res_ok.passed


def test_report_includes_separate_llm_and_docker_timing() -> None:
    from doctor.models import AttemptRecord, RunReport

    att = AttemptRecord(attempt=1, llm_s=2.5, docker_s=12.4, elapsed_s=15.0)
    rep = RunReport(
        run_id="r1",
        scenario="fixtures/missing_dependency",
        model="gemini-helium",
        status="FIXED",
        max_retries=3,
        elapsed_s=30.0,
        baseline_docker_s=14.0,
        total_llm_s=2.5,
        total_docker_s=26.4,
        attempts=[att],
    )
    payload = rep.to_dict()
    assert payload["baseline_docker_s"] == 14.0
    assert payload["total_llm_s"] == 2.5
    assert payload["total_docker_s"] == 26.4
    assert payload["attempts"][0]["llm_s"] == 2.5
    assert payload["attempts"][0]["docker_s"] == 12.4


def test_verifier_tf_transform_and_listener_preservation() -> None:
    from doctor.models import TransformInfo

    tf_fixture = Path(__file__).resolve().parent.parent / "fixtures" / "bad_tf_frame"
    spec = load_expect_spec(tf_fixture / "expect.yaml")
    files = {
        "src/demo_pkg/demo_pkg/tf_listener.py": (
            "self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)\n"
            "self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())\n"
        )
    }
    broken_ev = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        launch_output="[tf_listener-2] TF_WAIT: \"base_link\" passed to lookupTransform does not exist",
        nodes=["/static_tf_pub", "/tf_listener"],
        transforms={"map->base_link": TransformInfo("map", "base_link", False, "frame missing")},
    )
    res_bad = verify(spec, broken_ev, workspace_files=files)
    assert not res_bad.passed
    assert any(c.name == "transform:map->base_link" and not c.passed for c in res_bad.checks)

    # Weakening tf_listener to match base_lnk must fail even if TF passes
    weakened_files = {
        "src/demo_pkg/demo_pkg/tf_listener.py": (
            "self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)\n"
            "self.tf_buffer.lookup_transform('map', 'base_lnk', rclpy.time.Time())\n"
        )
    }
    healthy_ev = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="ok",
        launch_ok=True,
        launch_output="[tf_listener-2] TF_OK: map->base_link",
        nodes=["/static_tf_pub", "/tf_listener"],
        transforms={"map->base_link": TransformInfo("map", "base_link", True, "")},
    )
    assert not verify(spec, healthy_ev, workspace_files=weakened_files).passed
    assert verify(spec, healthy_ev, workspace_files=files).passed


def test_llm_timeout_raises_api_error_immediately() -> None:
    import pytest
    from doctor.llm import GeminiClient, LLMAPIError, _is_timeout_error

    assert _is_timeout_error(TimeoutError("timed out"))
    assert _is_timeout_error(RuntimeError("ReadTimeout: request timed out"))

    client = GeminiClient(api_key="dummy-key", timeout_s=0.5, max_api_retries=2)
    calls = {"n": 0}

    def _timeout_create(**kwargs):
        calls["n"] += 1
        assert kwargs["timeout"] == 0.5
        raise TimeoutError("Read timed out")

    client._client.interactions.create = _timeout_create
    with pytest.raises(LLMAPIError, match="\\[timeout\\]") as exc_info:
        client.propose_patch("sys", "prompt")
    assert exc_info.value.timed_out is True
    assert calls["n"] == 1
