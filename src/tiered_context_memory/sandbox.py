from __future__ import annotations

import asyncio
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol


class ToolRiskLevel(str, Enum):
    READ_ONLY = "read_only"
    WRITE_OR_EXTERNAL = "write_or_external"


@dataclass(slots=True)
class ToolCallRequest:
    tool_name: str
    command: list[str]
    risk_level: ToolRiskLevel = ToolRiskLevel.READ_ONLY
    timeout_sec: float = 5.0
    approval_token: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SandboxResult:
    status: Literal["ok", "timeout", "error", "approval_required", "blocked"]
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    duration_ms: float = 0.0
    pending_approval_id: str | None = None
    reason: str | None = None


class SandboxExecutor(Protocol):
    async def execute(self, request: ToolCallRequest) -> SandboxResult: ...


class IsolatedSandboxExecutor:
    """Hand-Brain Separation sandbox runner with Fail-Closed approval & secret-env stripping.

    Mirrors production managed-agent guardrails:
    1. Per-tool risk gate: `write_or_external` calls are Fail-Closed until explicitly approved.
    2. Vault isolation: strips all host env secrets (`*_KEY`, `*_TOKEN`, `*_SECRET`) before spawn.
    3. Command allowlist & wall-clock timeout circuit-breaker (`process.kill()`).
    4. Ephemeral clean working directory per execution.
    """

    DEFAULT_SAFE_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "HOME")

    def __init__(
        self,
        *,
        allowed_binaries: set[str] | None = None,
        max_output_chars: int = 8000,
    ) -> None:
        self._allowed_binaries = allowed_binaries or {"python3", "echo", "cat", "ls", "pwd"}
        self._max_output_chars = max_output_chars
        self._approved_tokens: set[str] = set()
        self._pending_approvals: dict[str, ToolCallRequest] = {}

    def approve(self, approval_id: str) -> str:
        """Human operator approves a pending high-risk tool call and receives a single-use token."""
        if approval_id not in self._pending_approvals:
            raise KeyError(f"Unknown pending approval_id: {approval_id}")
        token = f"apv_{uuid.uuid4().hex[:12]}"
        self._approved_tokens.add(token)
        del self._pending_approvals[approval_id]
        return token

    @property
    def pending_approvals(self) -> dict[str, ToolCallRequest]:
        return dict(self._pending_approvals)

    def _build_sanitized_env(self) -> dict[str, str]:
        return {k: os.environ[k] for k in self.DEFAULT_SAFE_ENV_KEYS if k in os.environ}

    async def execute(self, request: ToolCallRequest) -> SandboxResult:
        if not request.command:
            return SandboxResult(status="blocked", reason="Empty command rejected")

        binary = os.path.basename(request.command[0])
        if binary not in self._allowed_binaries:
            return SandboxResult(
                status="blocked",
                reason=f"Binary '{binary}' is not in sandbox allowlist {sorted(self._allowed_binaries)}",
            )

        # Fail-Closed gate for write/external mutations
        if request.risk_level == ToolRiskLevel.WRITE_OR_EXTERNAL:
            if not request.approval_token or request.approval_token not in self._approved_tokens:
                approval_id = f"req_{uuid.uuid4().hex[:10]}"
                self._pending_approvals[approval_id] = request
                return SandboxResult(
                    status="approval_required",
                    pending_approval_id=approval_id,
                    reason=f"Tool '{request.tool_name}' requires explicit human approval before execution.",
                )
            # Single-use consumption
            self._approved_tokens.discard(request.approval_token)

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="jarvis2_sandbox_") as workdir:
            proc = await asyncio.create_subprocess_exec(
                *request.command,
                cwd=workdir,
                env=self._build_sanitized_env(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=request.timeout_sec,
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return SandboxResult(
                    status="timeout",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    reason=f"Execution exceeded timeout={request.timeout_sec}s and was terminated",
                )

        duration_ms = (time.perf_counter() - t0) * 1000
        stdout_txt = stdout_b.decode("utf-8", errors="replace")[: self._max_output_chars]
        stderr_txt = stderr_b.decode("utf-8", errors="replace")[: self._max_output_chars]
        status: Literal["ok", "error"] = "ok" if proc.returncode == 0 else "error"
        return SandboxResult(
            status=status,
            stdout=stdout_txt,
            stderr=stderr_txt,
            exit_code=proc.returncode,
            duration_ms=duration_ms,
        )


class DockerSandboxExecutor:
    """Containerized sandbox adapter wrapping `docker run --rm --network none --read-only`."""

    def __init__(
        self,
        image: str = "python:3.12-slim",
        *,
        memory_limit: str = "256m",
        cpu_limit: str = "0.5",
        disable_network: bool = True,
    ) -> None:
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.disable_network = disable_network

    def build_docker_argv(self, command: list[str]) -> list[str]:
        argv = [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--pids-limit",
            "64",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
        ]
        if self.disable_network:
            argv.extend(["--network", "none"])
        argv.append(self.image)
        argv.extend(command)
        return argv
