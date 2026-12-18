from __future__ import annotations

import asyncio
import json
import os
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .manager import TieredContextManager
from .models import CachePlacementPolicy, ContextBudget
from .prompt_cache import PrefixCacheSimulator
from .sandbox import IsolatedSandboxExecutor, ToolCallRequest, ToolRiskLevel
from .tokenizer import HeuristicTokenCounter


@dataclass(slots=True)
class EvalCaseResult:
    case_id: str
    category: str
    passed: bool
    latency_ms: float
    detail: str


@dataclass(slots=True)
class GoldenEvalReport:
    total_cases: int
    passed_cases: int
    pass_rate: float
    p95_latency_ms: float
    prefix_cache_hit_rate: float
    naive_baseline_hit_rate: float
    cases: list[EvalCaseResult]

    def to_markdown(self) -> str:
        lines = [
            "# Jarvis-2 Golden Dataset Eval Scorecard",
            "",
            f"- **Pass Rate**: `{self.passed_cases}/{self.total_cases}` (`{self.pass_rate:.1%}`)",
            f"- **P95 Case Latency**: `{self.p95_latency_ms:.2f} ms`",
            f"- **Prefix Cache Hit Rate**: `{self.prefix_cache_hit_rate:.1%}` vs Naive Rolling Baseline `{self.naive_baseline_hit_rate:.1%}`",
            "",
            "| Case ID | Category | Result | Latency (ms) | Detail |",
            "|---|---|---|---:|---|",
        ]
        for c in self.cases:
            icon = "PASS" if c.passed else "FAIL"
            lines.append(f"| `{c.case_id}` | {c.category} | **{icon}** | {c.latency_ms:.2f} | {c.detail} |")
        return "\n".join(lines)


async def run_golden_eval() -> GoldenEvalReport:
    """15-scenario Golden Dataset Eval Harness covering memory, prefix caching, sandbox, and recovery."""
    results: list[EvalCaseResult] = []
    tiered_cache_rates: list[float] = []
    naive_cache_rates: list[float] = []

    async def run_case(case_id: str, category: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            ok, detail = await fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(
            EvalCaseResult(
                case_id=case_id,
                category=category,
                passed=ok,
                latency_ms=(time.perf_counter() - t0) * 1000,
                detail=detail,
            )
        )

    # --- Category 1: Constraint Survival (3 cases) ---
    for idx, (lang_tag, rule_text) in enumerate(
        [
            ("en_json", "ALWAYS output valid JSON with no markdown fences"),
            ("zh_budget", "预算上限严格不超过 500 美元且禁止未经确认扣款"),
            ("code_guard", "NEVER execute rm -rf or drop production tables"),
        ],
        start=1,
    ):
        async def _constraint_case(rt: str = rule_text, cid: int = idx) -> tuple[bool, str]:
            mgr = TieredContextManager(
                session_id=f"eval_c_{cid}",
                system_prompt="Strict agent.",
                budget=ContextBudget(hard_max_tokens=450, high_watermark_tokens=260, low_watermark_tokens=130, min_recent_turns=2),
            )
            await mgr.add_message("user", f"constraint: {rt}")
            for i in range(12):
                await mgr.add_message("user", f"Filler turn {i} discussing long background context and unrelated trivia " * 2)
                await mgr.wait_for_compaction()
            prompt = mgr.build_prompt()
            joined = "\n".join(m["content"] for m in prompt.messages)
            ok = (len(mgr.frozen_summaries) >= 1) and (rt in joined)
            detail = f"epochs={len(mgr.frozen_summaries)}, preserved={rt in joined}"
            mgr.close()
            return ok, detail

        await run_case(f"C0{idx}_{lang_tag}", "Constraint Survival", _constraint_case)

    # --- Category 2: Entity Superseding & Conflict Resolution (3 cases) ---
    for idx, (k, v1, v2) in enumerate(
        [
            ("target_city", "Tokyo", "Singapore"),
            ("primary_lang", "Swift", "Python"),
            ("deploy_region", "cn-beijing", "ap-southeast-1"),
        ],
        start=1,
    ):
        async def _entity_case(key: str = k, old_v: str = v1, new_v: str = v2, eid: int = idx) -> tuple[bool, str]:
            mgr = TieredContextManager(session_id=f"eval_e_{eid}", system_prompt="Assistant.")
            await mgr.add_message("user", f"Set {key} = {old_v}")
            await mgr.add_message("user", f"Actually change {key} to {new_v}")
            rec = mgr.entities.get(key)
            hist = mgr.store.load_entity_history(f"eval_e_{eid}", key)
            ok = rec is not None and rec.value == new_v and rec.version == 2 and len(hist) == 2
            detail = f"{key}: {old_v}->{rec.value if rec else None} (v{rec.version if rec else 0}, hist={len(hist)})"
            mgr.close()
            return ok, detail

        await run_case(f"E0{idx}_{k}", "Entity Resolution", _entity_case)

    # --- Category 3: Prefix Cache Alignment across 3 Placement Policies (3 cases) ---
    for idx, policy in enumerate(
        [
            CachePlacementPolicy.BEFORE_LATEST_USER,
            CachePlacementPolicy.TRAILING_STATE,
            CachePlacementPolicy.EPOCH_PINNED,
        ],
        start=1,
    ):
        async def _cache_case(pol: CachePlacementPolicy = policy, pid: int = idx) -> tuple[bool, str]:
            sys_p = "You are a production AI Agent runtime specializing in long-horizon engineering tasks."
            tok = HeuristicTokenCounter()
            naive_sim = PrefixCacheSimulator(tok)
            naive_hist: list[dict[str, str]] = []
            naive_sum = ""

            mgr = TieredContextManager(
                session_id=f"eval_p_{pid}",
                system_prompt=sys_p,
                budget=ContextBudget(
                    hard_max_tokens=1800,
                    high_watermark_tokens=1000,
                    low_watermark_tokens=450,
                    min_recent_turns=4,
                    min_compact_batch=6,
                    placement_policy=pol,
                ),
            )
            tiered_sim = PrefixCacheSimulator(mgr.tokenizer)
            for t in range(1, 19):
                u = f"Step {t}: analyze distributed sandbox scheduling and token caching metrics for tenant {t}."
                a = f"Result {t}: verified sandbox warm-pool latency and prefix stability for step {t}."
                naive_hist.append({"role": "user", "content": u})
                if len(naive_hist) > 4:
                    ev = naive_hist.pop(0)
                    naive_sum += f" | {ev['content'][:30]}"
                npay = [{"role": "system", "content": sys_p}]
                if naive_sum:
                    npay.append({"role": "system", "content": f"Summary: {naive_sum}"})
                npay.extend(naive_hist)
                naive_sim.record_request(npay)
                naive_hist.append({"role": "assistant", "content": a})

                await mgr.add_message("user", u)
                await mgr.wait_for_compaction()
                tiered_sim.record_request(mgr.build_prompt().messages)
                await mgr.add_message("assistant", a)
                await mgr.wait_for_compaction()

            tr = tiered_sim.overall_hit_rate
            nr = naive_sim.overall_hit_rate
            tiered_cache_rates.append(tr)
            naive_cache_rates.append(nr)
            ok = tr >= 0.72 and (tr - nr) >= 0.45
            detail = f"policy={pol.value}, tiered={tr:.1%} vs naive={nr:.1%}"
            mgr.close()
            return ok, detail

        await run_case(f"P0{idx}_{policy.value}", "Prefix Cache Alignment", _cache_case)

    # --- Category 4: Sandbox Fail-Closed, Secret Isolation & Timeout Circuit-Breaker (3 cases) ---
    async def _sb_approval() -> tuple[bool, str]:
        sb = IsolatedSandboxExecutor()
        req = ToolCallRequest(
            tool_name="deploy_config",
            command=["echo", "applied"],
            risk_level=ToolRiskLevel.WRITE_OR_EXTERNAL,
        )
        r1 = await sb.execute(req)
        if r1.status != "approval_required" or not r1.pending_approval_id:
            return False, f"expected approval_required, got {r1.status}"
        token = sb.approve(r1.pending_approval_id)
        req.approval_token = token
        r2 = await sb.execute(req)
        return (r2.status == "ok" and "applied" in r2.stdout), f"blocked->approved->{r2.status}"

    async def _sb_secret_strip() -> tuple[bool, str]:
        os.environ["JARVIS2_FAKE_SECRET_KEY"] = "super_secret_do_not_leak"
        try:
            sb = IsolatedSandboxExecutor()
            res = await sb.execute(
                ToolCallRequest(
                    tool_name="inspect_env",
                    command=["python3", "-c", "import os; print(os.environ.get('JARVIS2_FAKE_SECRET_KEY', 'STRIPPED'))"],
                )
            )
            ok = res.status == "ok" and "STRIPPED" in res.stdout and "super_secret" not in res.stdout
            return ok, f"env_check={res.stdout.strip()}"
        finally:
            os.environ.pop("JARVIS2_FAKE_SECRET_KEY", None)

    async def _sb_timeout() -> tuple[bool, str]:
        sb = IsolatedSandboxExecutor()
        res = await sb.execute(
            ToolCallRequest(
                tool_name="infinite_loop",
                command=["python3", "-c", "import time; time.sleep(5)"],
                timeout_sec=0.15,
            )
        )
        return (res.status == "timeout" and res.duration_ms < 1000), f"status={res.status}, dur={res.duration_ms:.1f}ms"

    await run_case("S01_fail_closed_approval", "Sandbox Guardrails", _sb_approval)
    await run_case("S02_vault_secret_isolation", "Sandbox Guardrails", _sb_secret_strip)
    await run_case("S03_timeout_circuit_breaker", "Sandbox Guardrails", _sb_timeout)

    # --- Category 5: Offloading, Disallowed Binary Block & Cold Restart Determinism (3 cases) ---
    async def _giant_offload() -> tuple[bool, str]:
        mgr = TieredContextManager(
            session_id="eval_offload",
            system_prompt="Agent.",
            budget=ContextBudget(max_single_message_tokens=150),
        )
        big = "BEGIN_LOG\n" + ("line payload 0123456789\n" * 300) + "END_SENTINEL"
        msg = await mgr.add_message("tool", big)
        restored = mgr.retrieve_blob(msg.offloaded_blob_id or "")
        ok = msg.offloaded_blob_id is not None and restored == big and "END_SENTINEL" in msg.content
        mgr.close()
        return ok, f"blob={msg.offloaded_blob_id}, stub_tokens={msg.tokens}"

    async def _blocked_binary() -> tuple[bool, str]:
        sb = IsolatedSandboxExecutor()
        res = await sb.execute(ToolCallRequest(tool_name="danger", command=["rm", "-rf", "/"]))
        return (res.status == "blocked"), f"status={res.status}"

    async def _cold_restart() -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "restart.db"
            b = ContextBudget(hard_max_tokens=500, high_watermark_tokens=260, low_watermark_tokens=130, min_recent_turns=2)
            m1 = TieredContextManager("eval_rs", "Sys.", db_path=db, budget=b)
            await m1.add_message("user", "constraint: Keep answers concise")
            for i in range(7):
                await m1.add_message("user", f"Msg {i}: architectural evaluation trade-offs for agent memory.")
                await m1.wait_for_compaction()
            p1 = m1.build_prompt()
            m1.close()

            m2 = TieredContextManager("eval_rs", "Sys.", db_path=db, budget=b)
            p2 = m2.build_prompt()
            ok = p1.stable_prefix_hash == p2.stable_prefix_hash and p1.messages == p2.messages
            m2.close()
            return ok, f"prefix_hash={p2.stable_prefix_hash}"

    await run_case("R01_giant_blob_offload", "Resilience & Recovery", _giant_offload)
    await run_case("R02_binary_allowlist_block", "Resilience & Recovery", _blocked_binary)
    await run_case("R03_sqlite_cold_restart", "Resilience & Recovery", _cold_restart)

    latencies = sorted(r.latency_ms for r in results)
    p95_idx = min(len(latencies) - 1, int(len(latencies) * 0.95))
    passed = sum(1 for r in results if r.passed)
    return GoldenEvalReport(
        total_cases=len(results),
        passed_cases=passed,
        pass_rate=passed / len(results),
        p95_latency_ms=latencies[p95_idx],
        prefix_cache_hit_rate=statistics.mean(tiered_cache_rates),
        naive_baseline_hit_rate=statistics.mean(naive_cache_rates),
        cases=results,
    )


if __name__ == "__main__":
    report = asyncio.run(run_golden_eval())
    print(report.to_markdown())
    if report.passed_cases != report.total_cases:
        raise SystemExit(1)
