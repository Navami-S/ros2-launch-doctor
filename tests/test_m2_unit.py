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


def _fake_hanging_worker(api_key, model, timeout_s, system_instruction, prompt, result_queue) -> None:
    import time
    time.sleep(30.0)
    result_queue.put({"ok": True, "payload": {}, "usage": None})


def _fake_timeout_worker(api_key, model, timeout_s, system_instruction, prompt, result_queue) -> None:
    result_queue.put(
        {
            "ok": False,
            "error_type": "TimeoutError",
            "message": "Read timed out",
            "rate_limited": False,
            "timed_out": True,
        }
    )


def test_llm_timeout_raises_api_error_immediately() -> None:
    import time
    import pytest
    from doctor.llm import (
        DEFAULT_MODEL,
        DEFAULT_TIMEOUT_S,
        GeminiClient,
        LLMAPIError,
        _is_timeout_error,
    )

    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"
    assert DEFAULT_TIMEOUT_S == 90.0
    assert _is_timeout_error(TimeoutError("timed out"))
    assert _is_timeout_error(RuntimeError("ReadTimeout: request timed out"))

    # 1. Worker reports timeout -> immediate LLMAPIError without retry
    client = GeminiClient(
        api_key="dummy-key",
        timeout_s=5.0,
        max_api_retries=2,
        worker_fn=_fake_timeout_worker,
    )
    with pytest.raises(LLMAPIError, match="\\[timeout\\]") as exc_info:
        client.propose_patch("sys", "prompt")
    assert exc_info.value.timed_out is True
    assert client.last_api_attempts == 1

    # 2. Fake hanging subprocess -> hard wall-clock kill enforces limit
    hanging = GeminiClient(
        api_key="dummy-key",
        timeout_s=0.6,
        max_api_retries=2,
        worker_fn=_fake_hanging_worker,
    )
    t0 = time.monotonic()
    with pytest.raises(LLMAPIError, match="killed") as hang_exc:
        hanging.propose_patch("sys", "prompt")
    elapsed = time.monotonic() - t0
    assert hang_exc.value.timed_out is True
    assert hanging.last_api_attempts == 1
    assert elapsed < 4.0


def test_describe_intent_and_baseline_prompt_isolation() -> None:
    from doctor.agent import build_baseline_prompt, describe_intent
    from doctor.models import TransformInfo

    qos_fixture = Path(__file__).resolve().parent.parent / "fixtures" / "qos_mismatch"
    spec = load_expect_spec(qos_fixture / "expect.yaml")
    intent = describe_intent(spec)
    assert "/talker" in intent
    assert "/listener" in intent
    assert "/chatter" in intent
    assert "compatible QoS" in intent
    assert "RECEIVED: hello #" in intent

    ev = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="build log line",
        launch_ok=True,
        launch_output="launch log line",
        nodes=["/secret_node_probe"],
        topics={
            "/chatter": TopicInfo(
                "/chatter",
                ["std_msgs/msg/String"],
                1,
                1,
                SAMPLE_TOPIC_INFO_INCOMPATIBLE,
            )
        },
        echoed_messages={"/chatter": "ECHOED_PROBE_PAYLOAD"},
        transforms={"map->base_link": TransformInfo("map", "base_link", False, "TF_PROBE_ERR")},
        tf_frames_yaml="base_lnk: parent map",
    )
    prompt = build_baseline_prompt(ev, {"src/demo_pkg/demo_pkg/talker.py": "print('hi')"}, intent)
    assert "## Intended Behaviour" in prompt
    assert "## Build and Launch Logs" in prompt
    assert "build log line" in prompt
    assert "launch log line" in prompt
    assert "=== FILE: src/demo_pkg/demo_pkg/talker.py ===" in prompt
    # Must exclude graph, QoS, echoed messages, TF probes, checks, and retry history.
    for forbidden in (
        "/secret_node_probe",
        "Reliability: BEST_EFFORT",
        "ECHOED_PROBE_PAYLOAD",
        "TF_PROBE_ERR",
        "base_lnk: parent map",
        "## Verification Checks",
        "## Previous Failed Attempts",
    ):
        assert forbidden not in prompt


def test_run_doctor_baseline_enforces_single_attempt_and_records_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    import json
    from doctor import loop
    from doctor.models import PatchProposal

    fixture = Path(__file__).resolve().parent.parent / "fixtures" / "topic_mismatch"
    calls = {"n": 0, "prompts": []}

    class FakeSandbox:
        def __init__(self, workspace, image, run_id):
            self.container_name = "fake-container"
            self.domain_id = 42

        def start(self):
            pass

        def build(self):
            return True, 0, "ok"

        def start_launch(self, pkg, lf):
            return True

        def stop_launch(self):
            pass

        def cleanup(self):
            pass

    class FakeLLM:
        def propose_patch(self, system_instruction, prompt):
            calls["n"] += 1
            calls["prompts"].append(prompt)
            return PatchProposal(
                diagnosis="wrong guess",
                target_file="src/demo_pkg/launch/demo.launch.py",
                search="remappings=[('chatter', '/chatter_out')],",
                replace="remappings=[('chatter', '/still_wrong')],",
                rationale="intentionally bad",
            )

    def fake_inspect(sandbox, spec, build_ok, build_exit_code, build_output, launch_ok):
        return Evidence(
            build_ok=build_ok,
            build_exit_code=build_exit_code,
            build_output=build_output,
            launch_ok=launch_ok,
            launch_output="[talker-1] PUBLISHED: hello #0",
            nodes=["/listener", "/talker"],
            topics={
                "/chatter": TopicInfo("/chatter", ["std_msgs/msg/String"], 0, 1),
                "/chatter_out": TopicInfo("/chatter_out", ["std_msgs/msg/String"], 1, 0),
            },
        )

    monkeypatch.setattr(loop, "DockerSandbox", FakeSandbox)
    monkeypatch.setattr(loop, "inspect_runtime", fake_inspect)

    report = loop.run_doctor(
        scenario_dir=fixture,
        max_retries=3,
        runs_dir=tmp_path,
        model="gemini-3.5-flash-lite",
        mode="baseline",
        llm_timeout_s=90.0,
        llm_client=FakeLLM(),
    )
    assert calls["n"] == 1
    assert report.mode == "baseline"
    assert report.max_retries == 1
    assert report.llm_timeout_s == 90.0
    assert report.model == "gemini-3.5-flash-lite"
    assert report.status == "UNRESOLVED"
    assert len(report.attempts) == 1
    assert "## Verification Checks" not in calls["prompts"][0]
    assert "## Intended Behaviour" in calls["prompts"][0]

    saved = json.loads((tmp_path / report.run_id / "result.json").read_text(encoding="utf-8"))
    assert saved["mode"] == "baseline"
    assert saved["llm_timeout_s"] == 90.0
    assert saved["model"] == "gemini-3.5-flash-lite"


def test_run_eval_saves_incrementally_and_continues_after_error(tmp_path: Path) -> None:
    import json
    from doctor.models import AttemptRecord, RunReport
    from scripts.run_eval import format_tables, run_eval

    seen = []

    def fake_runner(
        scenario_dir, image, max_retries, runs_dir, model, mode, llm_timeout_s
    ):
        seen.append((str(scenario_dir), mode, model, llm_timeout_s))
        if Path(scenario_dir).name == "qos_mismatch" and mode == "doctor":
            raise RuntimeError("simulated crash")
        status = "ERROR" if Path(scenario_dir).name == "bad_tf_frame" else "FIXED"
        err = "[timeout] exceeded 120s" if status == "ERROR" else None
        run_id = f"r_{len(seen)}"
        rep = RunReport(
            run_id=run_id,
            scenario=str(scenario_dir),
            model=model,
            mode=mode,
            llm_timeout_s=llm_timeout_s,
            status=status,
            max_retries=1 if mode == "baseline" else 3,
            elapsed_s=10.0,
            total_llm_s=4.0,
            total_docker_s=6.0,
            attempts=[] if status == "ERROR" else [AttemptRecord(attempt=1)],
            error=err,
        )
        rep.save_json(runs_dir / run_id / "result.json")
        return rep

    summary_path = run_eval(
        scenarios=["fixtures/qos_mismatch", "fixtures/bad_tf_frame", "fixtures/topic_mismatch"],
        modes=["doctor", "baseline"],
        repeats=1,
        runs_dir=tmp_path,
        model="gemini-3.5-flash-lite",
        llm_timeout_s=90.0,
        runner=fake_runner,
    )
    assert len(seen) == 6
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["model"] == "gemini-3.5-flash-lite"
    assert data["llm_timeout_s"] == 90.0
    assert len(data["runs"]) == 6

    by_key = {(s["scenario"], s["mode"]): s for s in data["summary"]}
    assert by_key[("qos_mismatch", "doctor")]["errors"] == 1
    assert by_key[("qos_mismatch", "doctor")]["scored_total"] == 0
    assert by_key[("bad_tf_frame", "doctor")]["errors"] == 1
    assert by_key[("topic_mismatch", "doctor")]["passed"] == 1
    assert by_key[("topic_mismatch", "doctor")]["scored_total"] == 1
    assert by_key[("topic_mismatch", "baseline")]["passed"] == 1

    table = format_tables(data["runs"], data["summary"])
    assert "ERRORs separated from repair pass/fail" in table
    assert "simulated crash" in table
