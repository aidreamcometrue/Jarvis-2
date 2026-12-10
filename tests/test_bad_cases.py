from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from tiered_context_memory import (
    CachePlacementPolicy,
    ContextBudget,
    EntityRecord,
    Message,
    PrefixCacheSimulator,
    TieredContextManager,
)


class SlowSummarizer:
    """Simulates a slow remote LLM summarizer to test async concurrency & single-flight locking."""

    def __init__(self, delay: float = 0.08) -> None:
        self.delay = delay
        self.calls = 0

    async def summarize(self, messages: list[Message], existing_entities: dict[str, EntityRecord]) -> str:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return f"Slow summary of seq {messages[0].seq}..{messages[-1].seq} ({len(messages)} turns)."


class FailingSummarizer:
    """Simulates an upstream LLM timeout / 503 outage during background compaction."""

    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, messages: list[Message], existing_entities: dict[str, EntityRecord]) -> str:
        self.calls += 1
        raise TimeoutError("Upstream LLM summary endpoint timed out")


class TestProductionBadCases(unittest.IsolatedAsyncioTestCase):
    async def test_bad_case_1_prefix_cache_stability_across_kv_mutations(self) -> None:
        """Bad Case 1: Mutating Entity/Preference KV must NOT invalidate the stable conversation prefix."""
        budget = ContextBudget(
            hard_max_tokens=2000,
            high_watermark_tokens=1600,
            low_watermark_tokens=900,
            min_recent_turns=4,
            placement_policy=CachePlacementPolicy.TRAILING_STATE,
        )
        mgr = TieredContextManager(
            session_id="bc1_cache_stability",
            system_prompt="You are a Personal Agent assistant.",
            budget=budget,
        )
        sim = PrefixCacheSimulator(mgr.tokenizer)

        await mgr.add_message("user", "Let's plan my relocation checklist for 2027.")
        await mgr.add_message("assistant", "Sure, let's break down visa, budget, and timeline.")
        p1 = mgr.build_prompt()
        sim.record_request(p1.messages)

        # Mutate KV state directly without adding a new turn -> stable prefix MUST stay byte-identical!
        mgr.set_entity("target_city", "Tokyo", category="entity")
        p2 = mgr.build_prompt()
        r2 = sim.record_request(p2.messages)

        self.assertEqual(p1.stable_prefix_hash, p2.stable_prefix_hash)
        self.assertGreater(r2.hit_rate, 0.70)

        # Add a new turn + mutate preference again -> entire previous stable prefix stays cached!
        await mgr.add_message("user", "preference: Keep answers crisp with bullet points.")
        p3 = mgr.build_prompt()
        r3 = sim.record_request(p3.messages)
        self.assertGreater(r3.cached_tokens, 0)
        self.assertEqual(p3.stable_prefix_messages[: len(p1.stable_prefix_messages)], p1.stable_prefix_messages)
        mgr.close()

    async def test_bad_case_2_hard_constraint_survives_multi_epoch_compaction(self) -> None:
        """Bad Case 2: Sliding-window amnesia — Turn 1 constraint must survive verbatim after 20+ noisy turns."""
        budget = ContextBudget(
            hard_max_tokens=500,
            high_watermark_tokens=320,
            low_watermark_tokens=160,
            min_recent_turns=2,
        )
        mgr = TieredContextManager(
            session_id="bc2_constraint_survival",
            system_prompt="You are a coding agent.",
            budget=budget,
        )

        secret_constraint = "NEVER use Python 2 syntax and ALWAYS output strict JSON"
        await mgr.add_message("user", f"constraint: {secret_constraint}")
        await mgr.add_message("assistant", "Acknowledged.")

        # Flood 16 noisy turns to force multiple compaction epochs
        for i in range(16):
            await mgr.add_message(
                "user",
                f"Noisy discussion turn {i}: talking about random logistics, weather, and filler details " * 3,
            )
            await mgr.add_message(
                "assistant",
                f"Reply {i}: acknowledged your filler details and continuing discussion " * 2,
            )
            await mgr.wait_for_compaction()

        self.assertGreaterEqual(len(mgr.frozen_summaries), 1)
        prompt = mgr.build_prompt()
        rendered_all = "\n".join(m["content"] for m in prompt.messages)

        # Even though Turn 1 was evicted from raw deque into frozen summaries, constraint MUST survive verbatim in KV!
        self.assertGreater(mgr.active_messages[0].seq, 1)
        self.assertIn(secret_constraint, rendered_all)
        mgr.close()

    async def test_bad_case_3_entity_contradiction_supersedes_stale_value(self) -> None:
        """Bad Case 3: Updating a previously stated entity supersedes old value and records audit trail."""
        mgr = TieredContextManager(
            session_id="bc3_contradiction",
            system_prompt="Travel planner agent.",
        )

        await mgr.add_message("user", "Set target_city = Tokyo")
        await mgr.add_message("assistant", "Got it, planning for Tokyo.")
        await mgr.add_message("user", "Actually change target_city to Singapore")

        entities = mgr.entities
        self.assertIn("target_city", entities)
        self.assertEqual(entities["target_city"].value, "Singapore")
        self.assertEqual(entities["target_city"].version, 2)

        # Prompt KV block must contain ONLY Singapore (not conflicting Tokyo in ACTIVE_MEMORY_KV)
        prompt = mgr.build_prompt()
        kv_blocks = [m["content"] for m in prompt.messages if "[ACTIVE_MEMORY_KV]" in m["content"]]
        self.assertEqual(len(kv_blocks), 1)
        self.assertIn("target_city (entity, v2): Singapore", kv_blocks[0])
        self.assertNotIn("Tokyo", kv_blocks[0])

        # Audit history in SQLite retains full lineage
        history = mgr.store.load_entity_history("bc3_contradiction", "target_city")
        self.assertEqual(len(history), 2)
        self.assertIsNone(history[0]["old_value"])
        self.assertEqual(history[0]["new_value"], "Tokyo")
        self.assertEqual(history[1]["old_value"], "Tokyo")
        self.assertEqual(history[1]["new_value"], "Singapore")
        mgr.close()

    async def test_bad_case_4_async_burst_race_no_duplicate_compaction_or_dropped_msgs(self) -> None:
        """Bad Case 4: Rapid burst of messages while background compaction is in-flight loses ZERO messages."""
        slow_sum = SlowSummarizer(delay=0.06)
        budget = ContextBudget(
            hard_max_tokens=800,
            high_watermark_tokens=220,
            low_watermark_tokens=100,
            min_recent_turns=2,
        )
        mgr = TieredContextManager(
            session_id="bc4_async_race",
            system_prompt="Agent.",
            budget=budget,
            summarizer=slow_sum,
        )

        # Burst 12 messages rapidly without awaiting compaction between turns
        for i in range(1, 13):
            await mgr.add_message(
                "user" if i % 2 == 1 else "assistant",
                f"Burst message #{i} with enough content to exceed high watermark quickly and trigger compaction.",
            )

        # Wait for in-flight compaction to settle
        await mgr.wait_for_compaction()

        # Verify single-flight prevented redundant concurrent compaction storms
        self.assertGreaterEqual(mgr.stats.skipped_single_flight, 1)
        self.assertEqual(mgr.stats.succeeded, slow_sum.calls)

        # Verify monotonic unbroken coverage: frozen_end_seq + 1 == first_active_seq, and last_active_seq == 12
        self.assertGreaterEqual(len(mgr.frozen_summaries), 1)
        last_compacted_seq = mgr.frozen_summaries[-1].end_seq
        active_seqs = [m.seq for m in mgr.active_messages]
        self.assertEqual(active_seqs[0], last_compacted_seq + 1)
        self.assertEqual(active_seqs[-1], 12)
        self.assertEqual(active_seqs, list(range(last_compacted_seq + 1, 13)))
        mgr.close()

    async def test_bad_case_5_summarizer_timeout_graceful_degradation(self) -> None:
        """Bad Case 5: Summarizer failure must NOT lose data or exceed hard_max_tokens."""
        failing = FailingSummarizer()
        budget = ContextBudget(
            hard_max_tokens=280,
            high_watermark_tokens=200,
            low_watermark_tokens=110,
            min_recent_turns=2,
        )
        mgr = TieredContextManager(
            session_id="bc5_timeout",
            system_prompt="Concise assistant.",
            budget=budget,
            summarizer=failing,
        )

        mgr.set_entity("budget_limit", "$500", category="constraint", pinned=True)
        for i in range(14):
            await mgr.add_message(
                "user",
                f"Turn {i}: Please analyze this moderately long engineering trade-off in detail with memory constraints.",
            )
            await mgr.wait_for_compaction()

        self.assertGreaterEqual(mgr.stats.failed, 1)
        self.assertIn("TimeoutError", mgr.stats.last_error or "")
        # Zero data loss in deque
        self.assertEqual(len(mgr.active_messages), 14)

        # Assembled prompt degrades gracefully under hard_max_tokens while preserving pinned KV & latest query!
        prompt = mgr.build_prompt()
        self.assertTrue(prompt.degraded)
        self.assertLessEqual(prompt.total_tokens, budget.hard_max_tokens)
        self.assertGreater(len(prompt.dropped_turn_seqs), 0)
        rendered = "\n".join(m["content"] for m in prompt.messages)
        self.assertIn("$500", rendered)
        self.assertIn("Turn 13:", prompt.messages[-1]["content"])
        mgr.close()

    async def test_bad_case_6_giant_tool_output_offloading(self) -> None:
        """Bad Case 6: Giant tool output is offloaded to SQLite blob without blowing up token budget."""
        budget = ContextBudget(
            hard_max_tokens=1200,
            high_watermark_tokens=900,
            low_watermark_tokens=500,
            max_single_message_tokens=180,
        )
        mgr = TieredContextManager(
            session_id="bc6_giant_tool",
            system_prompt="Tool-using agent.",
            budget=budget,
        )

        giant_log = "HEADER_START\n" + ("INFO [worker] verbose trace line 1234567890\n" * 400) + "FINAL_ERROR: OOMKilled"
        msg = await mgr.add_message("tool", giant_log)

        self.assertIsNotNone(msg.offloaded_blob_id)
        self.assertLess(msg.tokens, 300)
        self.assertIn("HEADER_START", msg.content)
        self.assertIn("FINAL_ERROR: OOMKilled", msg.content)
        self.assertIn("OFFLOADED", msg.content)

        # Full raw content remains retrievable on demand
        recovered = mgr.retrieve_blob(msg.offloaded_blob_id or "")
        self.assertEqual(recovered, giant_log)
        mgr.close()

    async def test_bad_case_7_sqlite_process_restart_recovery(self) -> None:
        """Bad Case 7: Closing and reopening manager from SQLite restores exact epochs, deque, KV, and prefix hash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "agent_mem.sqlite3"
            budget = ContextBudget(
                hard_max_tokens=600,
                high_watermark_tokens=300,
                low_watermark_tokens=150,
                min_recent_turns=2,
            )

            mgr1 = TieredContextManager(
                session_id="bc7_restart",
                system_prompt="Persistent Personal Agent.",
                db_path=db_file,
                budget=budget,
            )
            await mgr1.add_message("user", "constraint: Always speak English.")
            await mgr1.add_message("user", "Set target_role = Agent Runtime Architect")
            for i in range(8):
                await mgr1.add_message(
                    "user",
                    f"Session turn {i}: discussing architecture details and memory compaction trade-offs.",
                )
                await mgr1.wait_for_compaction()

            before_prompt = mgr1.build_prompt()
            before_epochs = len(mgr1.frozen_summaries)
            before_active_seqs = [m.seq for m in mgr1.active_messages]
            mgr1.close()

            # Simulate cold process restart
            mgr2 = TieredContextManager(
                session_id="bc7_restart",
                system_prompt="Persistent Personal Agent.",
                db_path=db_file,
                budget=budget,
            )
            after_prompt = mgr2.build_prompt()

            self.assertEqual(len(mgr2.frozen_summaries), before_epochs)
            self.assertEqual([m.seq for m in mgr2.active_messages], before_active_seqs)
            self.assertEqual(mgr2.entities["target_role"].value, "Agent Runtime Architect")
            self.assertEqual(before_prompt.stable_prefix_hash, after_prompt.stable_prefix_hash)
            self.assertEqual(before_prompt.messages, after_prompt.messages)
            mgr2.close()


if __name__ == "__main__":
    unittest.main()
