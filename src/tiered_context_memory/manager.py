from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from typing import Any

from .interfaces import EntityExtractor, ExtractiveSummarizer, RuleBasedEntityExtractor, Summarizer
from .models import (
    AssembledPrompt,
    CompactionStats,
    ContextBudget,
    EntityRecord,
    FactCategory,
    FrozenSummaryBlock,
    Message,
    Role,
)
from .prompt_cache import PrefixCacheAligner
from .store import SQLiteMemoryStore
from .tokenizer import HeuristicTokenCounter, TokenCounter


class TieredContextManager:
    """Three-tier short-term context memory manager aligned with LLM Prompt Caching.

    Tier 1 — Hot Buffer (`collections.deque`):
        In-memory recent turns with zero read latency and append-only prefix growth.
    Tier 2 — Async Epoch Summary Layer (`SQLite` frozen_summaries):
        Triggered with high/low-watermark hysteresis and single-flight locking.
        Produces immutable append-only epoch checkpoints so historical summaries
        never rewrite earlier prompt prefixes.
    Tier 3 — Global Entity & Preference KV Store (`SQLite` entity_kv + entity_history):
        Tracks constraints, preferences, and entities with superseding conflict resolution,
        TTL decay (excluding pinned constraints), and volatile-tail isolation.
    """

    def __init__(
        self,
        session_id: str,
        system_prompt: str,
        *,
        db_path: str | Path = ":memory:",
        budget: ContextBudget | None = None,
        tokenizer: TokenCounter | None = None,
        summarizer: Summarizer | None = None,
        entity_extractor: EntityExtractor | None = None,
    ) -> None:
        self.session_id = session_id
        self.system_prompt = system_prompt
        self.budget = budget or ContextBudget()
        self.tokenizer: TokenCounter = tokenizer or HeuristicTokenCounter()
        self.summarizer: Summarizer = summarizer or ExtractiveSummarizer()
        self.entity_extractor: EntityExtractor = entity_extractor or RuleBasedEntityExtractor()
        self.store = SQLiteMemoryStore(db_path)
        self.aligner = PrefixCacheAligner(self.tokenizer)

        self._deque: deque[Message] = deque()
        self._frozen_summaries: list[FrozenSummaryBlock] = []
        self._externalized_upto_epoch: int = 0
        self._entities: dict[str, EntityRecord] = {}
        self._pinned_epoch_entities: dict[str, EntityRecord] = {}
        self._compaction_task: asyncio.Task[None] | None = None
        self._compaction_lock = asyncio.Lock()
        self.stats = CompactionStats()

        self._restore_from_store()

    def _restore_from_store(self) -> None:
        self.store.ensure_session(self.session_id)
        self._frozen_summaries = self.store.load_frozen_summaries(self.session_id)
        self._externalized_upto_epoch = self.store.get_externalized_upto_epoch(self.session_id)
        self._deque = deque(self.store.load_active_messages(self.session_id))
        self._entities = self.store.load_entities(self.session_id)
        self._pinned_epoch_entities = dict(self._entities)

    def close(self) -> None:
        self.store.close()

    @property
    def active_messages(self) -> list[Message]:
        return list(self._deque)

    @property
    def frozen_summaries(self) -> list[FrozenSummaryBlock]:
        return list(self._frozen_summaries)

    @property
    def entities(self) -> dict[str, EntityRecord]:
        return dict(self._entities)

    @property
    def externalized_upto_epoch(self) -> int:
        return self._externalized_upto_epoch

    def retrieve_epoch(self, epoch_id: int) -> FrozenSummaryBlock | None:
        return self.store.get_frozen_summary(self.session_id, epoch_id)

    def retrieve_turns(self, start_seq: int, end_seq: int) -> list[Message]:
        return self.store.load_turns_range(self.session_id, start_seq, end_seq)

    def _visible_summary_tokens(self) -> int:
        externalized = [b for b in self._frozen_summaries if b.epoch_id <= self._externalized_upto_epoch]
        visible = [b for b in self._frozen_summaries if b.epoch_id > self._externalized_upto_epoch]
        ptr = self.aligner.format_externalized_pointer(externalized)
        ptr_tokens = self.tokenizer.count_message(ptr["role"], ptr["content"]) if ptr else 0
        return ptr_tokens + sum(b.tokens for b in visible)

    def _maybe_externalize_summaries(self) -> None:
        """Batch-externalize oldest frozen summary epochs when visible summaries exceed cap."""
        max_sum = self.budget.max_summary_tokens
        low_sum = self.budget.low_summary_tokens
        visible = [b for b in self._frozen_summaries if b.epoch_id > self._externalized_upto_epoch]
        if not visible:
            return
        if sum(b.tokens for b in visible) <= max_sum:
            return

        new_upto = self._externalized_upto_epoch
        remaining = list(visible)
        while remaining and sum(b.tokens for b in remaining) > low_sum:
            # Keep newest epoch visible if it fits inside max_sum by itself
            if len(remaining) == 1 and remaining[0].tokens <= max_sum:
                break
            popped = remaining.pop(0)
            new_upto = popped.epoch_id

        if new_upto > self._externalized_upto_epoch:
            self.store.set_externalized_upto_epoch(self.session_id, new_upto)
            self._externalized_upto_epoch = new_upto

    def _current_seq(self) -> int:
        if self._deque:
            return self._deque[-1].seq
        if self._frozen_summaries:
            return self._frozen_summaries[-1].end_seq
        return 0

    def _active_context_tokens(self) -> int:
        sys_tokens = self.tokenizer.count_message("system", self.system_prompt)
        summary_tokens = self._visible_summary_tokens()
        deque_tokens = sum(m.tokens for m in self._deque)
        return sys_tokens + summary_tokens + deque_tokens

    def _maybe_offload_oversized(self, role: Role, content: str) -> tuple[str, int, str | None]:
        tokens = self.tokenizer.count_message(role, content)
        if tokens <= self.budget.max_single_message_tokens:
            return content, tokens, None

        blob_id = self.store.save_offloaded_blob(self.session_id, self._current_seq() + 1, content)
        # Keep deterministic head + tail preview well within budget
        preview_budget_chars = max(160, self.budget.max_single_message_tokens * 2)
        half = preview_budget_chars // 2
        stub = (
            f"{content[:half]}\n"
            f"... [OFFLOADED {len(content)} chars -> blob_id={blob_id}; call retrieve_blob('{blob_id}') for full text] ...\n"
            f"{content[-half:]}"
        )
        return stub, self.tokenizer.count_message(role, stub), blob_id

    def retrieve_blob(self, blob_id: str) -> str | None:
        return self.store.get_offloaded_blob(blob_id)

    def set_entity(
        self,
        key: str,
        value: str,
        *,
        category: FactCategory = "entity",
        pinned: bool = False,
        confidence: float = 1.0,
        ttl_turns: int | None = None,
    ) -> EntityRecord:
        rec = self.store.upsert_entity(
            session_id=self.session_id,
            key=key,
            value=value,
            category=category,
            pinned=pinned,
            confidence=confidence,
            source_seq=self._current_seq(),
            ttl_turns=ttl_turns,
        )
        self._entities[key] = rec
        return rec

    def _get_live_entities(self) -> dict[str, EntityRecord]:
        cur_seq = self._current_seq()
        live: dict[str, EntityRecord] = {}
        for k, rec in self._entities.items():
            if rec.pinned or rec.ttl_turns is None:
                live[k] = rec
            elif (cur_seq - rec.source_seq) <= rec.ttl_turns:
                live[k] = rec
        return live

    async def add_message(
        self,
        role: Role,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        auto_compact: bool = True,
    ) -> Message:
        """Append a message to the hot deque + SQLite, update KV state, and trigger async compaction if needed."""
        effective_content, tokens, blob_id = self._maybe_offload_oversized(role, content)
        msg = self.store.append_message(
            session_id=self.session_id,
            role=role,
            content=effective_content,
            tokens=tokens,
            metadata=metadata,
            offloaded_blob_id=blob_id,
        )
        self._deque.append(msg)

        # Tier 3: Real-time entity/preference/constraint extraction
        extracted = await self.entity_extractor.extract(msg)
        for key, value, category, pinned in extracted:
            rec = self.store.upsert_entity(
                session_id=self.session_id,
                key=key,
                value=value,
                category=category,
                pinned=pinned,
                source_seq=msg.seq,
            )
            self._entities[key] = rec

        # Tier 2: Hysteresis async compaction trigger
        if auto_compact and self._should_compact():
            self.trigger_background_compaction()

        return msg

    def _should_compact(self) -> bool:
        if (len(self._deque) - self.budget.min_recent_turns) < self.budget.min_compact_batch:
            return False
        return self._active_context_tokens() >= self.budget.high_watermark_tokens

    def _select_compaction_slice(self) -> list[Message]:
        """Select oldest batch of deque turns to compact down to `low_watermark_tokens`."""
        snapshot = list(self._deque)
        max_compactable = len(snapshot) - self.budget.min_recent_turns
        if max_compactable <= 0:
            return []

        sys_and_summary = self.tokenizer.count_message("system", self.system_prompt) + self._visible_summary_tokens()
        remaining_tokens = sys_and_summary + sum(m.tokens for m in snapshot)
        selected: list[Message] = []

        for msg in snapshot[:max_compactable]:
            selected.append(msg)
            remaining_tokens -= msg.tokens
            if remaining_tokens <= self.budget.low_watermark_tokens:
                break

        return selected

    def trigger_background_compaction(self) -> asyncio.Task[None] | None:
        """Non-blocking single-flight background compaction trigger."""
        if self._compaction_task is not None and not self._compaction_task.done():
            self.stats.skipped_single_flight += 1
            return self._compaction_task

        self.stats.triggered += 1
        self._compaction_task = asyncio.create_task(self._run_compaction())
        return self._compaction_task

    async def wait_for_compaction(self) -> None:
        if self._compaction_task is not None:
            await self._compaction_task

    async def _run_compaction(self) -> None:
        async with self._compaction_lock:
            batch = self._select_compaction_slice()
            if not batch:
                return

            start_seq = batch[0].seq
            end_seq = batch[-1].seq
            entities_snapshot = self._get_live_entities()

            try:
                summary_text = await self.summarizer.summarize(batch, entities_snapshot)
                formatted_tokens = self.tokenizer.count_message(
                    "system",
                    f"[FROZEN_MEMORY_EPOCH #0 | turns {start_seq}-{end_seq}]\n{summary_text}",
                )
                block = self.store.commit_frozen_summary(
                    session_id=self.session_id,
                    start_seq=start_seq,
                    end_seq=end_seq,
                    summary_text=summary_text,
                    tokens=formatted_tokens,
                )
            except Exception as exc:
                # Graceful failure degradation: preserve deque untouched, record error
                self.stats.failed += 1
                self.stats.last_error = f"{type(exc).__name__}: {exc}"
                return

            # Commit in-memory state: pop ONLY seq <= end_seq so mid-flight new messages survive intact!
            self._frozen_summaries.append(block)
            while self._deque and self._deque[0].seq <= end_seq:
                self._deque.popleft()
            self._maybe_externalize_summaries()
            self._pinned_epoch_entities = self._get_live_entities()
            self.stats.succeeded += 1
            self.stats.last_error = None

    def build_prompt(self) -> AssembledPrompt:
        return self.aligner.assemble(
            system_prompt=self.system_prompt,
            frozen_summaries=self._frozen_summaries,
            active_messages=list(self._deque),
            active_entities=self._get_live_entities(),
            budget=self.budget,
            pinned_epoch_entities=self._pinned_epoch_entities,
            externalized_upto_epoch=self._externalized_upto_epoch,
        )
