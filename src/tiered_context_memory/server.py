from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator

from .manager import TieredContextManager
from .models import ContextBudget
from .prompt_cache import PrefixCacheSimulator
from .sandbox import IsolatedSandboxExecutor, ToolCallRequest, ToolRiskLevel


class ManagedAgentRuntimeService:
    """Stateful Responses-API-style Agent Runtime coordinating Memory + Prefix Cache + Sandbox.

    Can be driven directly in Python/async tests, served via the built-in zero-dependency
    async SSE HTTP server (`run_sse_server`), or mounted onto FastAPI (`create_fastapi_app`).
    """

    def __init__(
        self,
        *,
        system_prompt: str = "You are Jarvis-2, a production-grade Personal Agent runtime.",
        db_path: str | Path = ":memory:",
        budget: ContextBudget | None = None,
    ) -> None:
        self._system_prompt = system_prompt
        self._db_path = db_path
        self._budget = budget or ContextBudget()
        self._sessions: dict[str, TieredContextManager] = {}
        self._simulators: dict[str, PrefixCacheSimulator] = {}
        self.sandbox = IsolatedSandboxExecutor()

    def get_session(self, session_id: str) -> TieredContextManager:
        if session_id not in self._sessions:
            mgr = TieredContextManager(
                session_id=session_id,
                system_prompt=self._system_prompt,
                db_path=self._db_path,
                budget=self._budget,
            )
            self._sessions[session_id] = mgr
            self._simulators[session_id] = PrefixCacheSimulator(mgr.tokenizer)
        return self._sessions[session_id]

    def close(self) -> None:
        for mgr in self._sessions.values():
            mgr.close()
        self._sessions.clear()

    async def handle_response_stream(
        self,
        session_id: str,
        user_input: str,
        *,
        tool_call: ToolCallRequest | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields structured Responses-API-like SSE event frames for a single turn."""
        mgr = self.get_session(session_id)
        sim = self._simulators[session_id]

        msg = await mgr.add_message("user", user_input)
        yield {
            "event": "input.accepted",
            "data": {"session_id": session_id, "seq": msg.seq, "tokens": msg.tokens},
        }

        if tool_call is not None:
            tool_res = await self.sandbox.execute(tool_call)
            if tool_res.status == "approval_required":
                yield {
                    "event": "tool.approval_required",
                    "data": {
                        "tool_name": tool_call.tool_name,
                        "pending_approval_id": tool_res.pending_approval_id,
                        "reason": tool_res.reason,
                    },
                }
                return
            tool_payload = tool_res.stdout if tool_res.status == "ok" else (tool_res.reason or tool_res.stderr)
            tmsg = await mgr.add_message("tool", f"[{tool_call.tool_name}:{tool_res.status}] {tool_payload}")
            yield {
                "event": "tool.completed",
                "data": {
                    "tool_name": tool_call.tool_name,
                    "status": tool_res.status,
                    "duration_ms": round(tool_res.duration_ms, 2),
                    "offloaded_blob_id": tmsg.offloaded_blob_id,
                },
            }

        await mgr.wait_for_compaction()
        assembled = mgr.build_prompt()
        cache_report = sim.record_request(assembled.messages)

        yield {
            "event": "memory.assembled",
            "data": {
                "total_tokens": assembled.total_tokens,
                "stable_prefix_tokens": assembled.stable_prefix_tokens,
                "stable_prefix_hash": assembled.stable_prefix_hash,
                "frozen_epochs": assembled.frozen_epoch_count,
                "active_kv_count": assembled.active_kv_count,
                "degraded": assembled.degraded,
            },
        }
        yield {
            "event": "prefix_cache.metrics",
            "data": {
                "turn_index": cache_report.turn_index,
                "cached_tokens": cache_report.cached_tokens,
                "hit_rate": round(cache_report.hit_rate, 4),
                "overall_hit_rate": round(sim.overall_hit_rate, 4),
            },
        }

        reply_text = (
            f"Processed turn #{msg.seq} (epochs={assembled.frozen_epoch_count}, "
            f"kv={assembled.active_kv_count}, prefix_hash={assembled.stable_prefix_hash})."
        )
        amsg = await mgr.add_message("assistant", reply_text)
        yield {
            "event": "response.completed",
            "data": {"seq": amsg.seq, "content": reply_text},
        }

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        mgr = self.get_session(session_id)
        sim = self._simulators[session_id]
        return {
            "session_id": session_id,
            "active_turns": len(mgr.active_messages),
            "frozen_epochs": len(mgr.frozen_summaries),
            "entities": {k: asdict(v) for k, v in mgr.entities.items()},
            "compaction_stats": asdict(mgr.stats),
            "overall_prefix_cache_hit_rate": round(sim.overall_hit_rate, 4),
        }


def format_sse(event: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


async def start_async_sse_server(
    service: ManagedAgentRuntimeService,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[asyncio.Server, int]:
    """Zero-dependency asyncio HTTP/1.1 + SSE server for Managed Agents runtime demos & CI tests."""

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("utf-8", errors="replace").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                if b":" in line:
                    k, v = line.decode("utf-8", errors="replace").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body_raw = await reader.readexactly(content_len) if content_len > 0 else b""
            body = json.loads(body_raw.decode("utf-8")) if body_raw else {}

            if method == "GET" and path == "/health":
                payload = json.dumps({"ok": True, "service": "jarvis-2-runtime"}).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + payload
                )
                await writer.drain()
                return

            if method == "POST" and path.startswith("/v1/sessions/") and path.endswith("/responses"):
                session_id = path.split("/")[3]
                user_input = str(body.get("input", ""))
                tool_spec = body.get("tool_call")
                tool_req = None
                if isinstance(tool_spec, dict):
                    tool_req = ToolCallRequest(
                        tool_name=str(tool_spec["tool_name"]),
                        command=[str(x) for x in tool_spec["command"]],
                        risk_level=ToolRiskLevel(tool_spec.get("risk_level", "read_only")),
                        timeout_sec=float(tool_spec.get("timeout_sec", 5.0)),
                        approval_token=tool_spec.get("approval_token"),
                    )

                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                async for evt in service.handle_response_stream(session_id, user_input, tool_call=tool_req):
                    writer.write(format_sse(evt["event"], evt["data"]))
                    await writer.drain()
                return

            if method == "GET" and path.startswith("/v1/sessions/") and path.endswith("/state"):
                session_id = path.split("/")[3]
                payload = json.dumps(service.get_session_state(session_id), ensure_ascii=False).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    + payload
                )
                await writer.drain()
                return

            not_found = b'{"error":"not_found"}'
            writer.write(
                b"HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(not_found)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + not_found
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle_client, host, port)
    actual_port = server.sockets[0].getsockname()[1]
    return server, actual_port
