from __future__ import annotations

import asyncio
import json
import unittest

from tiered_context_memory import (
    DockerSandboxExecutor,
    ManagedAgentRuntimeService,
    ToolCallRequest,
    ToolRiskLevel,
    run_golden_eval,
    start_async_sse_server,
)


class TestV02RuntimeSandboxAndEval(unittest.IsolatedAsyncioTestCase):
    async def test_sse_streaming_endpoint_and_fail_closed_approval_flow(self) -> None:
        svc = ManagedAgentRuntimeService()
        server, port = await start_async_sse_server(svc)
        try:
            # 1) Normal streaming turn with read-only sandbox tool
            body = json.dumps(
                {
                    "input": "constraint: Always return JSON",
                    "tool_call": {
                        "tool_name": "echo_check",
                        "command": ["echo", "sandbox_ok"],
                        "risk_level": "read_only",
                    },
                }
            ).encode("utf-8")

            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                f"POST /v1/sessions/sess_sse/responses HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
            raw_resp = (await reader.read()).decode("utf-8")
            writer.close()
            await writer.wait_closed()

            self.assertIn("200 OK", raw_resp)
            self.assertIn("text/event-stream", raw_resp)
            self.assertIn("event: tool.completed", raw_resp)
            self.assertIn("event: memory.assembled", raw_resp)
            self.assertIn("event: prefix_cache.metrics", raw_resp)
            self.assertIn("event: response.completed", raw_resp)

            # 2) Write/external tool without approval triggers Fail-Closed approval_required
            events = [
                e
                async for e in svc.handle_response_stream(
                    "sess_sse",
                    "Deploy config now",
                    tool_call=ToolCallRequest(
                        tool_name="prod_deploy",
                        command=["echo", "deployed"],
                        risk_level=ToolRiskLevel.WRITE_OR_EXTERNAL,
                    ),
                )
            ]
            self.assertEqual(events[-1]["event"], "tool.approval_required")
            pending_id = events[-1]["data"]["pending_approval_id"]
            token = svc.sandbox.approve(pending_id)

            # 3) Retry with approved single-use token succeeds
            events2 = [
                e
                async for e in svc.handle_response_stream(
                    "sess_sse",
                    "Proceed after approval",
                    tool_call=ToolCallRequest(
                        tool_name="prod_deploy",
                        command=["echo", "deployed"],
                        risk_level=ToolRiskLevel.WRITE_OR_EXTERNAL,
                        approval_token=token,
                    ),
                )
            ]
            self.assertTrue(any(e["event"] == "tool.completed" and e["data"]["status"] == "ok" for e in events2))
        finally:
            server.close()
            await server.wait_closed()
            svc.close()

    async def test_docker_sandbox_argv_hardening(self) -> None:
        dk = DockerSandboxExecutor(image="python:3.12-slim", memory_limit="256m", cpu_limit="0.5")
        argv = dk.build_docker_argv(["python3", "-c", "print(1)"])
        self.assertIn("--read-only", argv)
        self.assertIn("--network", argv)
        self.assertIn("none", argv)
        self.assertIn("--pids-limit", argv)

    async def test_15_scenario_golden_eval_passes_100_percent(self) -> None:
        report = await run_golden_eval()
        print("\n" + report.to_markdown())
        self.assertEqual(report.total_cases, 15)
        self.assertEqual(report.passed_cases, 15)
        self.assertGreater(report.prefix_cache_hit_rate, 0.75)
        self.assertLess(report.naive_baseline_hit_rate, 0.25)


if __name__ == "__main__":
    unittest.main()
