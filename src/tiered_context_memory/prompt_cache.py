from __future__ import annotations

import hashlib
import json

from .models import (
    AssembledPrompt,
    CacheHitReport,
    CachePlacementPolicy,
    ContextBudget,
    EntityRecord,
    FrozenSummaryBlock,
    Message,
)
from .tokenizer import TokenCounter


class PrefixCacheAligner:
    """Assembles LLM messages with strict prefix-cache stability boundaries.

    Design invariant:
        Zone 0 (System Prompt) + Zone 1 (Append-only Frozen Summary Checkpoints)
        + Zone 2 (Monotonically growing Active Deque) form a deterministic,
        byte-identical prefix across turns within the same compaction epoch.

        Volatile Entity/Preference KV mutations are isolated at the tail (or
        epoch-pinned with tail deltas), preventing KV updates or rolling summaries
        from invalidating cached conversation prefixes.
    """

    def __init__(self, tokenizer: TokenCounter) -> None:
        self._tok = tokenizer

    @staticmethod
    def format_epoch_summary(block: FrozenSummaryBlock) -> dict[str, str]:
        return {
            "role": "system",
            "content": (
                f"[FROZEN_MEMORY_EPOCH #{block.epoch_id} | turns {block.start_seq}-{block.end_seq}]\n"
                f"{block.summary_text}"
            ),
        }

    @staticmethod
    def format_entity_kv(entities: dict[str, EntityRecord], title: str = "ACTIVE_MEMORY_KV") -> dict[str, str] | None:
        if not entities:
            return None
        # Canonical deterministic ordering: pinned constraints first, then sorted by key
        ordered = sorted(entities.values(), key=lambda e: (0 if e.pinned else 1, e.category, e.key))
        lines = [f"[{title}]"]
        for rec in ordered:
            tag = "PINNED|" if rec.pinned else ""
            lines.append(f"- {rec.key} ({tag}{rec.category}, v{rec.version}): {rec.value}")
        return {"role": "system", "content": "\n".join(lines)}

    @staticmethod
    def hash_messages(messages: list[dict[str, str]]) -> str:
        canonical = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def assemble(
        self,
        system_prompt: str,
        frozen_summaries: list[FrozenSummaryBlock],
        active_messages: list[Message],
        active_entities: dict[str, EntityRecord],
        budget: ContextBudget,
        pinned_epoch_entities: dict[str, EntityRecord] | None = None,
    ) -> AssembledPrompt:
        static_prefix: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for block in frozen_summaries:
            static_prefix.append(self.format_epoch_summary(block))

        policy = budget.placement_policy
        pinned_block: dict[str, str] | None = None
        volatile_kv_block: dict[str, str] | None = None

        if policy == CachePlacementPolicy.EPOCH_PINNED:
            base_kv = pinned_epoch_entities or {}
            pinned_block = self.format_entity_kv(base_kv, title="EPOCH_PINNED_MEMORY_KV")
            if pinned_block is not None:
                static_prefix.append(pinned_block)
            # Only emit changed/new keys as tiny volatile delta
            delta_entities = {
                k: v
                for k, v in active_entities.items()
                if k not in base_kv or base_kv[k].value != v.value or base_kv[k].version != v.version
            }
            volatile_kv_block = self.format_entity_kv(delta_entities, title="VOLATILE_KV_DELTA")
        else:
            volatile_kv_block = self.format_entity_kv(active_entities, title="ACTIVE_MEMORY_KV")

        # Hard-budget graceful degradation guard (e.g. if async compaction failed or is in-flight)
        prefix_base_tokens = sum(self._tok.count_message(m["role"], m["content"]) for m in static_prefix)
        kv_tokens = (
            self._tok.count_message(volatile_kv_block["role"], volatile_kv_block["content"])
            if volatile_kv_block
            else 0
        )

        selected_msgs = list(active_messages)
        dropped_seqs: list[int] = []
        degraded = False

        def current_total(msgs: list[Message]) -> int:
            return prefix_base_tokens + kv_tokens + sum(m.tokens for m in msgs)

        # Always protect at least the latest message (never drop the current user query)
        while len(selected_msgs) > 1 and current_total(selected_msgs) > budget.hard_max_tokens:
            dropped = selected_msgs.pop(0)
            dropped_seqs.append(dropped.seq)
            degraded = True

        # Assemble according to cache placement policy
        if policy == CachePlacementPolicy.TRAILING_STATE:
            deque_dicts = [m.to_llm_dict() for m in selected_msgs]
            stable_prefix = static_prefix + deque_dicts
            final_messages = list(stable_prefix)
            if volatile_kv_block is not None:
                final_messages.append(volatile_kv_block)
        else:
            # BEFORE_LATEST_USER or EPOCH_PINNED: keep last user turn at the end
            if selected_msgs and selected_msgs[-1].role == "user":
                prior_dicts = [m.to_llm_dict() for m in selected_msgs[:-1]]
                latest_user = selected_msgs[-1].to_llm_dict()
                stable_prefix = static_prefix + prior_dicts
                final_messages = list(stable_prefix)
                if volatile_kv_block is not None:
                    final_messages.append(volatile_kv_block)
                final_messages.append(latest_user)
            else:
                deque_dicts = [m.to_llm_dict() for m in selected_msgs]
                stable_prefix = static_prefix + deque_dicts
                final_messages = list(stable_prefix)
                if volatile_kv_block is not None:
                    final_messages.append(volatile_kv_block)

        stable_tokens = sum(self._tok.count_message(m["role"], m["content"]) for m in stable_prefix)
        total_tokens = sum(self._tok.count_message(m["role"], m["content"]) for m in final_messages)

        return AssembledPrompt(
            messages=final_messages,
            total_tokens=total_tokens,
            stable_prefix_messages=stable_prefix,
            stable_prefix_tokens=stable_tokens,
            stable_prefix_hash=self.hash_messages(stable_prefix),
            volatile_tail_tokens=total_tokens - stable_tokens,
            degraded=degraded,
            dropped_turn_seqs=dropped_seqs,
            active_kv_count=len(active_entities),
            frozen_epoch_count=len(frozen_summaries),
        )


class PrefixCacheSimulator:
    """Simulates provider-side exact-prefix KV prompt caching across sequential turns.

    Matches how OpenAI / Anthropic / Ark Prefix Caching works:
    caches the longest byte-identical message prefix shared with the immediately preceding request
    (or any active cached prefix in the cache table).
    """

    def __init__(self, tokenizer: TokenCounter) -> None:
        self._tok = tokenizer
        self._prev_messages: list[dict[str, str]] = []
        self._history: list[CacheHitReport] = []

    def record_request(self, messages: list[dict[str, str]]) -> CacheHitReport:
        cached_tokens = 0
        for prev_m, cur_m in zip(self._prev_messages, messages):
            if prev_m["role"] == cur_m["role"] and prev_m["content"] == cur_m["content"]:
                cached_tokens += self._tok.count_message(cur_m["role"], cur_m["content"])
            else:
                break

        total_tokens = sum(self._tok.count_message(m["role"], m["content"]) for m in messages)
        hit_rate = (cached_tokens / total_tokens) if total_tokens > 0 else 0.0
        report = CacheHitReport(
            turn_index=len(self._history) + 1,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            hit_rate=hit_rate,
            prefix_hash=PrefixCacheAligner.hash_messages(messages),
        )
        self._prev_messages = list(messages)
        self._history.append(report)
        return report

    @property
    def reports(self) -> list[CacheHitReport]:
        return list(self._history)

    @property
    def overall_hit_rate(self) -> float:
        """Token-weighted cache hit rate excluding Turn 1 (cold start)."""
        if len(self._history) <= 1:
            return 0.0
        warm = self._history[1:]
        total = sum(r.total_tokens for r in warm)
        cached = sum(r.cached_tokens for r in warm)
        return (cached / total) if total > 0 else 0.0
