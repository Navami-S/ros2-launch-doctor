from __future__ import annotations

from pathlib import Path
import pytest

from doctor.agent import build_prompt, parse_proposal
from doctor.inspector import (
    parse_node_list,
    parse_topic_info_verbose,
    parse_topic_list_with_types,
)
from doctor.llm import load_dotenv_file
from doctor.models import AttemptRecord, CheckResult, Evidence, PatchProposal, TopicInfo
from doctor.sandbox import PatchValidationError, TempWorkspace
from doctor.verifier import load_expect_spec, verify

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "topic_mismatch"


def test_temp_workspace_copies_only_src_and_preserves_original() -> None:
    ws = TempWorkspace(FIXTURE_DIR)
    try:
        assert (ws.src_dir / "demo_pkg" / "launch" / "demo.launch.py").is_file()
        assert not (ws.root / "expect.yaml").exists()
        assert ws.is_clean()
        files = ws.read_files()
        assert "src/demo_pkg/launch/demo.launch.py" in files
        assert all(not p.endswith("expect.yaml") for p in files)
    finally:
        ws.cleanup()


def test_apply_patch_and_rollback_restore_exact_baseline() -> None:
    original_launch = (FIXTURE_DIR / "src/demo_pkg/launch/demo.launch.py").read_text(encoding="utf-8")
    ws = TempWorkspace(FIXTURE_DIR)
    try:
        proposal = PatchProposal(
            diagnosis="test bad patch",
            target_file="src/demo_pkg/launch/demo.launch.py",
            search="remappings=[('chatter', '/chatter_out')],",
            replace="remappings=[('chatter', '/still_wrong')],",
            rationale="verify rollback",
        )
        diff = ws.apply_patch(proposal)
        assert "-            remappings=[('chatter', '/chatter_out')]," in diff
        assert "+            remappings=[('chatter', '/still_wrong')]," in diff
        assert not ws.is_clean()

        ws.rollback()
        assert ws.is_clean()
        assert ws.diff() == ""
        restored = (ws.src_dir / "demo_pkg/launch/demo.launch.py").read_text(encoding="utf-8")
        assert restored == original_launch
        # Original fixture is never modified.
        assert (FIXTURE_DIR / "src/demo_pkg/launch/demo.launch.py").read_text(encoding="utf-8") == original_launch
    finally:
        ws.cleanup()


@pytest.mark.parametrize(
    "bad_target",
    [
        "expect.yaml",
        "src/expect.yaml",
        "../AGENTS.md",
        "/etc/passwd",
        "tests/test_m1_unit.py",
        "src/demo_pkg/test_something.py",
        "src/demo_pkg/tests/foo.py",
        "src/demo_pkg/does_not_exist.py",
    ],
)
def test_patch_validation_blocks_forbidden_and_escape_paths(bad_target: str) -> None:
    ws = TempWorkspace(FIXTURE_DIR)
    try:
        proposal = PatchProposal(
            diagnosis="attempt forbidden edit",
            target_file=bad_target,
            search="a",
            replace="b",
            rationale="should be blocked",
        )
        with pytest.raises(PatchValidationError):
            ws.apply_patch(proposal)
        assert ws.is_clean()
    finally:
        ws.cleanup()


def test_patch_validation_requires_unique_match() -> None:
    ws = TempWorkspace(FIXTURE_DIR)
    try:
        dup = PatchProposal(
            diagnosis="ambiguous",
            target_file="src/demo_pkg/launch/demo.launch.py",
            search="output='screen',",
            replace="output='log',",
            rationale="appears twice",
        )
        with pytest.raises(PatchValidationError, match="matched 2 times"):
            ws.apply_patch(dup)

        missing = PatchProposal(
            diagnosis="missing",
            target_file="src/demo_pkg/launch/demo.launch.py",
            search="NON_EXISTENT_SNIPPET",
            replace="foo",
            rationale="not found",
        )
        with pytest.raises(PatchValidationError, match="not found"):
            ws.apply_patch(missing)
        assert ws.is_clean()
    finally:
        ws.cleanup()


def test_inspector_parsers() -> None:
    nodes = parse_node_list("/talker\n/listener\n/talker\n")
    assert nodes == ["/listener", "/talker"]

    topics = parse_topic_list_with_types(
        "/chatter [std_msgs/msg/String]\n/rosout [rcl_interfaces/msg/Log]\n"
    )
    assert topics == {
        "/chatter": ["std_msgs/msg/String"],
        "/rosout": ["rcl_interfaces/msg/Log"],
    }

    info_text = """
Type: std_msgs/msg/String
Publisher count: 1
Subscription count: 2
"""
    assert parse_topic_info_verbose(info_text) == (1, 2)


def test_verifier_passes_only_with_pub_sub_and_live_messages() -> None:
    spec = load_expect_spec(FIXTURE_DIR / "expect.yaml")

    broken = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="Summary: 1 package finished",
        launch_ok=True,
        launch_output="[talker-1] [INFO] PUBLISHED: hello #0",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo("/chatter", ["std_msgs/msg/String"], 0, 1),
            "/chatter_out": TopicInfo("/chatter_out", ["std_msgs/msg/String"], 1, 0),
        },
        echoed_messages={},
    )
    res_broken = verify(spec, broken)
    assert not res_broken.passed
    assert any(c.name == "topic_publishers:/chatter" and not c.passed for c in res_broken.checks)

    no_live_msg = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="Summary: 1 package finished",
        launch_ok=True,
        launch_output="[talker-1] [INFO] PUBLISHED: hello #0",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo("/chatter", ["std_msgs/msg/String"], 1, 1),
        },
        echoed_messages={},
    )
    res_no_msg = verify(spec, no_live_msg)
    assert not res_no_msg.passed
    assert any(c.name == "topic_live_message:/chatter" and not c.passed for c in res_no_msg.checks)

    healthy = Evidence(
        build_ok=True,
        build_exit_code=0,
        build_output="Summary: 1 package finished",
        launch_ok=True,
        launch_output="[talker-1] PUBLISHED: hello #0\n[listener-2] RECEIVED: hello #0",
        nodes=["/listener", "/talker"],
        topics={
            "/chatter": TopicInfo("/chatter", ["std_msgs/msg/String"], 1, 1),
        },
        echoed_messages={"/chatter": "data: 'hello #0'\n---"},
    )
    res_healthy = verify(spec, healthy)
    assert res_healthy.passed


def test_build_prompt_excludes_expect_file_and_includes_history() -> None:
    ws = TempWorkspace(FIXTURE_DIR)
    try:
        ev = Evidence(build_ok=True, build_exit_code=0, build_output="ok", launch_ok=True)
        checks = [CheckResult("topic_publishers:/chatter", False, "/chatter publisher_count=0 (required >= 1)")]
        history = [
            AttemptRecord(
                attempt=1,
                diagnosis="wrong remap guess",
                diff="-old\n+new",
                verdict="rollback",
                checks=checks,
            )
        ]
        prompt = build_prompt(ev, checks, ws.read_files(), history)
        assert "=== FILE: src/demo_pkg/launch/demo.launch.py ===" in prompt
        assert "expect.yaml" not in prompt
        assert "wrong remap guess" in prompt
        assert "-old" in prompt
    finally:
        ws.cleanup()


def test_parse_proposal_validation() -> None:
    valid = parse_proposal(
        {
            "diagnosis": "d",
            "target_file": "src/demo_pkg/launch/demo.launch.py",
            "search": "x",
            "replace": "y",
            "rationale": "r",
        }
    )
    assert valid.target_file == "src/demo_pkg/launch/demo.launch.py"
    with pytest.raises(ValueError):
        parse_proposal({"diagnosis": "d"})


def test_load_dotenv_file_does_not_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_DOCTOR_A=from_file\nTEST_DOCTOR_B=from_file\n", encoding="utf-8")
    monkeypatch.setenv("TEST_DOCTOR_A", "from_env")
    monkeypatch.delenv("TEST_DOCTOR_B", raising=False)
    load_dotenv_file(env_file)
    assert __import__("os").environ["TEST_DOCTOR_A"] == "from_env"
    assert __import__("os").environ["TEST_DOCTOR_B"] == "from_file"
