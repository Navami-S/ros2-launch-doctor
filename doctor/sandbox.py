from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Dict, List, Tuple

from doctor.models import PatchProposal

ALLOWED_EXTENSIONS = {".py", ".xml", ".yaml", ".yml", ".cfg", ".txt", ".json"}
FORBIDDEN_NAMES = {"expect.yaml", "expect.yml", ".env"}
MAX_READ_BYTES = 32_768
MAX_LOG_CHARS = 8_000


class PatchValidationError(ValueError):
    """Raised when a proposed patch violates safety or matching rules."""


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def combined(self) -> str:
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(self.stderr)
        return "\n".join(parts)


def _tail(text: str, limit: int = MAX_LOG_CHARS) -> str:
    if len(text) <= limit:
        return text
    return "...[truncated]...\n" + text[-limit:]


def _run(cmd: List[str], timeout: float = 60.0) -> CmdResult:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CmdResult(proc.returncode, proc.stdout, proc.stderr)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CmdResult(124, out, err + f"\n[timeout after {timeout:.1f}s]")


class TempWorkspace:
    """Isolated temporary copy of a ROS2 scenario's src/ with git rollback.

    Only `<scenario>/src` is copied. `expect.yaml`, tests, and the original
    scenario directory are never exposed here or mutated.
    """

    def __init__(self, scenario_dir: Path, prefix: str = "ros2_doctor_") -> None:
        self.scenario_dir = scenario_dir.resolve()
        self.src_origin = self.scenario_dir / "src"
        if not self.src_origin.is_dir():
            raise FileNotFoundError(f"Scenario src/ directory not found: {self.src_origin}")
        self.root = Path(tempfile.mkdtemp(prefix=prefix)).resolve()
        self.src_dir = self.root / "src"
        shutil.copytree(self.src_origin, self.src_dir, symlinks=False)
        self._init_git_baseline()

    def _git(self, *args: str) -> CmdResult:
        return _run(["git", "-C", str(self.root), *args], timeout=30.0)

    def _init_git_baseline(self) -> None:
        for cmd in (
            ("init", "-q"),
            ("config", "user.email", "doctor@local"),
            ("config", "user.name", "ROS2 Launch Doctor"),
            ("add", "-A"),
            ("commit", "-q", "-m", "baseline"),
        ):
            res = self._git(*cmd)
            if res.returncode != 0:
                raise RuntimeError(f"git {' '.join(cmd)} failed: {res.combined}")

    def read_files(self) -> Dict[str, str]:
        """Return readable source files keyed by path relative to workspace root."""
        files: Dict[str, str] = {}
        for path in sorted(self.src_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(self.root)
            if self._is_forbidden_rel(rel):
                continue
            if path.suffix and path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            try:
                if path.stat().st_size > MAX_READ_BYTES:
                    continue
                files[rel.as_posix()] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
        return files

    @staticmethod
    def _is_forbidden_rel(rel: Path) -> bool:
        parts = [p.lower() for p in rel.parts]
        if not parts:
            return True
        if parts[0] != "src":
            return True
        if ".git" in parts:
            return True
        if "tests" in parts or "test" in parts:
            return True
        name = parts[-1]
        if name in FORBIDDEN_NAMES:
            return True
        if name.startswith("test_") and name.endswith(".py"):
            return True
        return False

    def resolve_patch_target(self, target_file: str) -> Path:
        raw = target_file.strip().replace("\\", "/")
        if not raw:
            raise PatchValidationError("target_file is empty.")
        rel = Path(raw)
        if rel.is_absolute():
            raise PatchValidationError(f"target_file must be relative: {target_file}")
        if ".." in rel.parts:
            raise PatchValidationError(f"Path traversal not allowed: {target_file}")

        # Normalize optional leading './' and check target stays inside src/
        rel = Path(*[p for p in rel.parts if p != "."])
        if self._is_forbidden_rel(rel):
            raise PatchValidationError(
                f"Editing forbidden path is blocked (must be inside src/, never expect.yaml or tests): {target_file}"
            )

        candidate = self.root / rel
        if candidate.is_symlink():
            raise PatchValidationError(f"Editing symlinks is not allowed: {target_file}")
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.src_dir)
        except ValueError as exc:
            raise PatchValidationError(f"target_file escapes src/: {target_file}") from exc
        if not resolved.is_file():
            raise PatchValidationError(f"target_file does not exist in workspace: {target_file}")
        if resolved.suffix and resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise PatchValidationError(f"File extension not allowed for patching: {target_file}")
        return resolved

    def apply_patch(self, proposal: PatchProposal) -> str:
        """Validate and apply one exact single-match patch, returning git diff."""
        target = self.resolve_patch_target(proposal.target_file)
        if not proposal.search:
            raise PatchValidationError("search block must be non-empty.")
        if proposal.search == proposal.replace:
            raise PatchValidationError("replace block is identical to search block.")

        content = target.read_text(encoding="utf-8")
        count = content.count(proposal.search)
        if count == 0:
            raise PatchValidationError(
                f"search block not found in {proposal.target_file}."
            )
        if count > 1:
            raise PatchValidationError(
                f"search block matched {count} times in {proposal.target_file}; must match exactly once."
            )

        updated = content.replace(proposal.search, proposal.replace, 1)
        target.write_text(updated, encoding="utf-8")
        return self.diff()

    def diff(self) -> str:
        res = self._git("diff")
        return res.stdout

    def is_clean(self) -> bool:
        res = self._git("status", "--porcelain")
        return res.returncode == 0 and res.stdout.strip() == ""

    def rollback(self) -> None:
        self._git("checkout", "--", ".")
        self._git("clean", "-fd")

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class DockerSandbox:
    """Runs colcon build, ros2 launch, and CLI probes inside an isolated container."""

    def __init__(
        self,
        workspace: TempWorkspace,
        image: str,
        run_id: str,
        domain_id: int | None = None,
    ) -> None:
        self.workspace = workspace
        self.image = image
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "-", run_id)
        self.container_name = f"ros2-doctor-{safe_id}"
        self.domain_id = domain_id if domain_id is not None else random.randint(10, 99)
        self._started = False

    def start(self) -> None:
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            self.container_name,
            "-e",
            f"ROS_DOMAIN_ID={self.domain_id}",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{self.workspace.src_dir}:/ws/src:ro",
            self.image,
            "sleep",
            "infinity",
        ]
        res = _run(cmd, timeout=60.0)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to start Docker container: {res.combined.strip()}")
        self._started = True

    def exec_bash(self, script: str, timeout: float = 30.0) -> CmdResult:
        cmd = ["docker", "exec", self.container_name, "bash", "-lc", script]
        return _run(cmd, timeout=timeout)

    def exec_ros(self, command: str, timeout: float = 20.0) -> CmdResult:
        script = (
            "source /opt/ros/humble/setup.bash && "
            "if [ -f /ws/install/setup.bash ]; then source /ws/install/setup.bash; fi && "
            f"{command}"
        )
        return self.exec_bash(script, timeout=timeout)

    def build(self, timeout: float = 120.0) -> Tuple[bool, int, str]:
        script = (
            "rm -rf /ws/build /ws/install /ws/log && "
            "cd /ws && "
            "source /opt/ros/humble/setup.bash && "
            "colcon build --executor sequential"
        )
        res = self.exec_bash(script, timeout=timeout)
        return res.returncode == 0, res.returncode, _tail(res.combined)

    def start_launch(self, package: str, launch_file: str, timeout: float = 15.0) -> bool:
        pkg = shlex.quote(package)
        lf = shlex.quote(launch_file)
        inner = shlex.quote(
            "echo $$ > /ws/launch.pid && "
            "source /opt/ros/humble/setup.bash && "
            "source /ws/install/setup.bash && "
            f"exec ros2 launch {pkg} {lf}"
        )
        script = (
            "rm -f /ws/launch.log /ws/launch.pid && "
            f"setsid bash -c {inner} > /ws/launch.log 2>&1 < /dev/null & "
            "for i in 1 2 3 4 5 6; do "
            "  if [ -s /ws/launch.pid ]; then break; fi; "
            "  sleep 0.2; "
            "done; "
            "sleep 0.5 && "
            "test -s /ws/launch.pid && kill -0 $(cat /ws/launch.pid)"
        )
        res = self.exec_bash(script, timeout=timeout)
        return res.returncode == 0

    def stop_launch(self, timeout: float = 15.0) -> None:
        if not self._started:
            return
        script = (
            "if [ -f /ws/launch.pid ]; then "
            "  PID=$(cat /ws/launch.pid); "
            "  kill -TERM -\"$PID\" 2>/dev/null || kill -TERM \"$PID\" 2>/dev/null || true; "
            "  for i in 1 2 3 4; do "
            "    kill -0 \"$PID\" 2>/dev/null || break; "
            "    sleep 0.5; "
            "  done; "
            "  kill -KILL -\"$PID\" 2>/dev/null || kill -KILL \"$PID\" 2>/dev/null || true; "
            "  rm -f /ws/launch.pid; "
            "fi"
        )
        self.exec_bash(script, timeout=timeout)

    def read_launch_log(self, tail_lines: int = 120) -> str:
        res = self.exec_bash(f"tail -n {int(tail_lines)} /ws/launch.log 2>/dev/null || true", timeout=10.0)
        return _tail(res.combined)

    def cleanup(self) -> None:
        try:
            self.stop_launch()
        finally:
            if self._started:
                _run(["docker", "rm", "-f", self.container_name], timeout=30.0)
                self._started = False
