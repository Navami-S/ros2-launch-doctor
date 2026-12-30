from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TopicInfo:
    name: str
    msg_types: List[str] = field(default_factory=list)
    publisher_count: int = 0
    subscription_count: int = 0
    raw_info: str = ""
    publisher_qos: List[Dict[str, str]] = field(default_factory=list)
    subscription_qos: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class TransformInfo:
    parent_frame: str
    child_frame: str
    available: bool = False
    error: str = ""


@dataclass
class Evidence:
    build_ok: bool
    build_exit_code: int
    build_output: str
    launch_ok: bool = False
    launch_output: str = ""
    nodes: List[str] = field(default_factory=list)
    topics: Dict[str, TopicInfo] = field(default_factory=dict)
    echoed_messages: Dict[str, str] = field(default_factory=dict)
    transforms: Dict[str, TransformInfo] = field(default_factory=dict)
    tf_frames_yaml: str = ""
    errors: List[str] = field(default_factory=list)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class VerificationResult:
    passed: bool
    checks: List[CheckResult] = field(default_factory=list)


@dataclass
class PatchProposal:
    diagnosis: str
    target_file: str
    search: str
    replace: str
    rationale: str


@dataclass
class AttemptRecord:
    attempt: int
    diagnosis: str = ""
    patch: Optional[PatchProposal] = None
    patch_error: Optional[str] = None
    diff: str = ""
    build_ok: bool = False
    checks: List[CheckResult] = field(default_factory=list)
    verdict: str = "rollback"  # "keep" | "rollback"
    elapsed_s: float = 0.0
    llm_s: float = 0.0
    docker_s: float = 0.0
    evidence: Optional[Evidence] = None


@dataclass
class RunReport:
    run_id: str
    scenario: str
    model: str
    status: str  # "FIXED" | "UNRESOLVED" | "ALREADY_HEALTHY" | "ERROR"
    max_retries: int
    elapsed_s: float
    mode: str = "doctor"  # "doctor" | "baseline"
    llm_timeout_s: float = 120.0
    baseline_docker_s: float = 0.0
    total_llm_s: float = 0.0
    total_docker_s: float = 0.0
    baseline_checks: List[CheckResult] = field(default_factory=list)
    attempts: List[AttemptRecord] = field(default_factory=list)
    final_diff: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
