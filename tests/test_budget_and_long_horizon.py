from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from tiered_context_memory import (
    CachePlacementPolicy,
    ContextBudget,
    ContextBudgetExceededError,
    PrefixCacheSimulator,
    TieredContextManager,
)

SYS_PROMPT = "You are a production AI Agent runtime specializing in long-horizon engineering tasks."


class TestBudgetAndLongHorizon(unittest.IsolatedAsyncioTestCase):
    async def test_long_horizon_18_64_128_turns_zero_over_budget_all_policies(self) -> None:
        """All 3 placement policies enforce hard budget with 0 over-budget turns at 18, 64, and 128 turns."""
        budget_limit = 1800
        for turns in (18, 64, 128):
            for policy in CachePlacementPolicy:
                budget = ContextBudget(
                    hard_max_tokens=budget_limit,
                    high_watermark_tokens=1000,
                    low_watermark_tokens=450,
                    min_recent_turns=4,
                    min_compact_batch=6,
                    summary_budget_ratio=0.45,
                    placement_policy=policy,
                )
                mgr = TieredContextManager(
                    session_id=f"lh_{turns}_{policy.value}",
                    system_prompt=SYS_PROMPT,
                    budget=budget,
                )
                sim = PrefixCacheSimulator(mgr.tokenizer)
                try:
                    for t in range(1, turns + 1):
                        u = f"Step {t}: analyze distributed sandbox scheduling and token caching metrics for tenant {t}."
                        a = f"Result {t}: verified sandbox warm-pool latency and prefix stability for step {t}."
                        await mgr.add_message("user", u)
                        await mgr.wait_for_compaction()
                        prompt = mgr.build_prompt()
                        self.assertLessEqual(
                            prompt.total_tokens,
                            budget.input_budget_tokens,
                            msg=f"Exceeded budget on turn {t} ({turns} total, {policy.value})",
                        )
                        rec = sim.record_request(prompt.messages)
                        self.assertEqual(rec.total_tokens, prompt.total_tokens)
                        await mgr.add_message("assistant", a)
                        await mgr.wait_for_compaction()

                    peak = max(r.total_tokens for r in sim.reports)
                    self.assertLessEqual(peak, budget_limit)
                    self.assertGreaterEqual(sim.overall_hit_rate, 0.70)
                    if turns >= 64:
                        # Externalization must activate and keep full history recoverable in SQLite
                        self.assertGreater(mgr.externalized_upto_epoch, 0)
                        ep1 = mgr.retrieve_epoch(1)
                        self.assertIsNotNone(ep1)
                        raw_turns = mgr.retrieve_turns(ep1.start_seq, ep1.end_seq)
                        self.assertGreater(len(raw_turns), 0)
                finally:
                    mgr.close()

    async def test_turn1_constraint_turn30_revision_and_turn60_stale_summary(self) -> None:
        """Pinned constraint & revised entity survive verbatim past turn 60+ externalization."""
        budget = ContextBudget(
            hard_max_tokens=1200,
            high_watermark_tokens=720,
            low_watermark_tokens=360,
            min_recent_turns=4,
            min_compact_batch=4,
            summary_budget_ratio=0.40,
        )
        mgr = TieredContextManager(
            session_id="rev_conflict_72",
            system_prompt="Strict runtime agent.",
            budget=budget,
        )
        try:
            await mgr.add_message("user", "constraint: NEVER drop audit logs or fake PASS status")
            await mgr.add_message("user", "Set deploy_target = staging-us")
            for t in range(1, 73):
                if t == 30:
                    await mgr.add_message("user", "Actually change deploy_target to sg-prod-ark")
                elif t == 60:
                    # Simulate stale historical mention that must NOT override Tier 3 KV
                    await mgr.add_message("assistant", "Stale note from earlier summary: deploy_target was staging-us.")
                else:
                    await mgr.add_message("user", f"Turn {t}: checking runtime lease recovery and evidence checks.")
                await mgr.wait_for_compaction()

            prompt = mgr.build_prompt()
            self.assertLessEqual(prompt.total_tokens, budget.input_budget_tokens)
            self.assertGreater(mgr.externalized_upto_epoch, 0)

            kv_blocks = [m["content"] for m in prompt.messages if "[ACTIVE_MEMORY_KV]" in m["content"]]
            self.assertEqual(len(kv_blocks), 1)
            self.assertIn("NEVER drop audit logs or fake PASS status", kv_blocks[0])
            self.assertIn("deploy_target (entity, v2): sg-prod-ark", kv_blocks[0])
            self.assertNotIn("staging-us", kv_blocks[0])

            hist = mgr.store.load_entity_history("rev_conflict_72", "deploy_target")
            self.assertEqual([h["new_value"] for h in hist], ["staging-us", "sg-prod-ark"])
        finally:
            mgr.close()

    async def test_mandatory_overflow_raises_explicit_error_with_output_reserve(self) -> None:
        """When system + pinned KV + latest input exceed input budget, raise ContextBudgetExceededError."""
        budget = ContextBudget(
            hard_max_tokens=160,
            high_watermark_tokens=140,
            low_watermark_tokens=80,
            min_recent_turns=1,
            max_single_message_tokens=500,  # disable offloading to test mandatory refusal directly
            output_reserve_tokens=40,  # effective input budget = 120
        )
        mgr = TieredContextManager(
            session_id="mandatory_refusal",
            system_prompt="System instruction " * 10,
            budget=budget,
        )
        try:
            mgr.set_entity("hard_rule", "Keep all constraints verbatim " * 6, category="constraint", pinned=True)
            await mgr.add_message("user", "Current critical request " * 10, auto_compact=False)
            with self.assertRaises(ContextBudgetExceededError) as ctx:
                mgr.build_prompt()
            self.assertEqual(ctx.exception.input_budget, 120)
            self.assertGreater(ctx.exception.mandatory_tokens, 120)
            self.assertIn("pinned_kv", ctx.exception.breakdown)
        finally:
            mgr.close()

    async def test_non_pinned_kv_trimmed_before_refusing_pinned_constraints(self) -> None:
        """Under tight budget, optional non-pinned KV entries are trimmed while pinned constraints stay."""
        budget = ContextBudget(
            hard_max_tokens=220,
            high_watermark_tokens=180,
            low_watermark_tokens=90,
            min_recent_turns=1,
            max_single_message_tokens=500,
        )
        mgr = TieredContextManager(
            session_id="kv_trim_order",
            system_prompt="Agent.",
            budget=budget,
        )
        try:
            mgr.set_entity("must_keep", "ALWAYS preserve audit trail", category="constraint", pinned=True)
            mgr.set_entity("optional_note", "verbose non-critical preference details " * 25, category="preference")
            await mgr.add_message("user", "Short question.", auto_compact=False)
            prompt = mgr.build_prompt()
            self.assertLessEqual(prompt.total_tokens, budget.input_budget_tokens)
            self.assertTrue(prompt.degraded)
            self.assertIn("optional_note", prompt.dropped_kv_keys)
            joined = "\n".join(m["content"] for m in prompt.messages)
            self.assertIn("ALWAYS preserve audit trail", joined)
        finally:
            mgr.close()

    async def test_cold_restart_preserves_externalized_watermark_and_hash(self) -> None:
        """Reopening SQLite after externalization yields identical messages and prefix hash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "lh_restart.sqlite3"
            budget = ContextBudget(
                hard_max_tokens=1800,
                high_watermark_tokens=1000,
                low_watermark_tokens=450,
                min_recent_turns=4,
                min_compact_batch=6,
            )
            m1 = TieredContextManager("rs_ext", SYS_PROMPT, db_path=db_file, budget=budget)
            for t in range(1, 65):
                await m1.add_message("user", f"Step {t}: analyze sandbox scheduling and prefix caching for tenant {t}.")
                await m1.wait_for_compaction()
                await m1.add_message("assistant", f"Result {t}: verified sandbox warm-pool latency for step {t}.")
                await m1.wait_for_compaction()

            self.assertGreater(m1.externalized_upto_epoch, 0)
            p1 = m1.build_prompt()
            ext1 = m1.externalized_upto_epoch
            m1.close()

            m2 = TieredContextManager("rs_ext", SYS_PROMPT, db_path=db_file, budget=budget)
            try:
                p2 = m2.build_prompt()
                self.assertEqual(m2.externalized_upto_epoch, ext1)
                self.assertEqual(p1.externalized_epoch_ids, p2.externalized_epoch_ids)
                self.assertEqual(p1.stable_prefix_hash, p2.stable_prefix_hash)
                self.assertEqual(p1.messages, p2.messages)
            finally:
                m2.close()

    async def test_legacy_pre_v03_sqlite_schema_migrates_cleanly(self) -> None:
        """Pre-v0.3 databases missing `externalized_upto_epoch` migrate idempotently."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "legacy.sqlite3"
            conn = sqlite3.connect(db_file)
            conn.executescript(
                """
                CREATE TABLE sessions (
                    session_id TEXT PRIMARY KEY,
                    compacted_upto_seq INTEGER NOT NULL DEFAULT 0,
                    last_epoch_id INTEGER NOT NULL DEFAULT 0,
                    last_seq INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                INSERT INTO sessions VALUES ('old_sess', 0, 0, 0, 1.0, 1.0);
                """
            )
            conn.commit()
            conn.close()

            mgr = TieredContextManager("old_sess", "Legacy sys.", db_path=db_file)
            try:
                self.assertEqual(mgr.externalized_upto_epoch, 0)
                await mgr.add_message("user", "Hello after upgrade")
                self.assertEqual(len(mgr.active_messages), 1)
            finally:
                mgr.close()


if __name__ == "__main__":
    unittest.main()
