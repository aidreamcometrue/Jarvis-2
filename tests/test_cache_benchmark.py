from __future__ import annotations

import unittest

from tiered_context_memory import (
    CachePlacementPolicy,
    ContextBudget,
    HeuristicTokenCounter,
    PrefixCacheSimulator,
    TieredContextManager,
)


class TestPromptCacheBenchmark(unittest.IsolatedAsyncioTestCase):
    async def test_epoch_hysteresis_dramatically_beats_naive_rolling_summary(self) -> None:
        """Quantitative proof: Epoch-aligned hysteresis achieves high prefix-cache hit rate
        whereas naive rolling-summary sliding windows thrash the prefix cache every turn."""
        system_prompt = (
            "You are a senior Personal Agent specializing in architecture, travel logistics, "
            "and personal productivity workflows. Always be accurate, structured, and concise."
        )
        tok = HeuristicTokenCounter()

        # 1) Naive baseline: rolling summary mutated in-place at index 1 whenever turns > 4
        naive_sim = PrefixCacheSimulator(tok)
        naive_history: list[dict[str, str]] = []
        naive_rolling_summary = ""

        # 2) Our TieredContextManager with Hysteresis + Append-Only Frozen Epochs
        mgr = TieredContextManager(
            session_id="bench_cache",
            system_prompt=system_prompt,
            budget=ContextBudget(
                hard_max_tokens=2000,
                high_watermark_tokens=1100,
                low_watermark_tokens=500,
                min_recent_turns=4,
                min_compact_batch=6,
                placement_policy=CachePlacementPolicy.BEFORE_LATEST_USER,
            ),
        )
        tiered_sim = PrefixCacheSimulator(tok)

        turns = 24
        for i in range(1, turns + 1):
            user_text = (
                f"Turn {i}: Walk me through step {i} of building an agent memory harness "
                f"with SQLite WAL persistence, hysteresis compaction, and KV cache isolation."
            )
            assistant_text = (
                f"Answer {i}: Here is a structured breakdown for step {i}, covering schema invariants, "
                f"single-flight async locking, and prefix hash stability across epochs."
            )

            # Feed Naive baseline
            naive_history.append({"role": "user", "content": user_text})
            if len(naive_history) > 4:
                evicted = naive_history.pop(0)
                naive_rolling_summary += f" | {evicted['content'][:40]}"
            naive_payload = [{"role": "system", "content": system_prompt}]
            if naive_rolling_summary:
                naive_payload.append({"role": "system", "content": f"Rolling Summary: {naive_rolling_summary}"})
            naive_payload.extend(naive_history)
            naive_sim.record_request(naive_payload)
            naive_history.append({"role": "assistant", "content": assistant_text})

            # Feed TieredContextManager
            await mgr.add_message("user", user_text)
            await mgr.wait_for_compaction()
            prompt = mgr.build_prompt()
            tiered_sim.record_request(prompt.messages)
            await mgr.add_message("assistant", assistant_text)
            await mgr.wait_for_compaction()

        naive_rate = naive_sim.overall_hit_rate
        tiered_rate = tiered_sim.overall_hit_rate

        print(
            f"\n[Prompt Cache Benchmark | {turns} turns] "
            f"Naive Rolling Summary hit_rate={naive_rate:.1%} vs "
            f"Tiered Epoch Hysteresis hit_rate={tiered_rate:.1%} "
            f"(epochs={len(mgr.frozen_summaries)})"
        )

        # Tiered epoch hysteresis should outperform naive rolling summary by a wide margin (> 2x, typically 75%+ vs < 20%)
        self.assertGreater(tiered_rate, 0.70)
        self.assertLess(naive_rate, 0.30)
        self.assertGreater(tiered_rate - naive_rate, 0.45)
        mgr.close()


if __name__ == "__main__":
    unittest.main()
