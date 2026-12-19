from __future__ import annotations

import hashlib
import json

from .models import (
    AssembledPrompt,
    CacheHitReport,
    CachePlacementPolicy,
    ContextBudget,
    ContextBudgetExceededError,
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
    def format_externalized_pointer(epochs: list[FrozenSummaryBlock]) -> dict[str, str] | None:
        if not epochs:
            return None
        return {
            "role": "system",
            "content": (
                f"[EXTERNALIZED_MEMORY_EPOCHS #{epochs[0].epoch_id}-#{epochs[-1].epoch_id} "
                f"| turns {epochs[0].start_seq}-{epochs[-1].end_seq} "
                f"| stored in SQLite; call retrieve_epoch(id) or retrieve_turns(start,end)]"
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

    def _count_list(self, messages: list[dict[str, str]]) -> int:
        return sum(self._tok.count_message(m["role"], m["content"]) for m in messages)

    def _compose_parts(
        self,
        *,
        system_msg: dict[str, str],
        pointer_msg: dict[str, str] | None,
        visible_epochs: list[FrozenSummaryBlock],
        selected_msgs: list[Message],
        use_epoch_pinned: bool,
        base_kv: dict[str, EntityRecord],
        active_kv: dict[str, EntityRecord],
        policy: CachePlacementPolicy,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        static_prefix: list[dict[str, str]] = [system_msg]
        if pointer_msg is not None:
            static_prefix.append(pointer_msg)
        for block in visible_epochs:
            static_prefix.append(self.format_epoch_summary(block))

        volatile_kv_block: dict[str, str] | None = None
        if use_epoch_pinned:
            pinned_block = self.format_entity_kv(base_kv, title="EPOCH_PINNED_MEMORY_KV")
            if pinned_block is not None:
                static_prefix.append(pinned_block)
            delta_entities = {
                k: v
                for k, v in active_kv.items()
                if k not in base_kv or base_kv[k].value != v.value or base_kv[k].version != v.version
            }
            volatile_kv_block = self.format_entity_kv(delta_entities, title="VOLATILE_KV_DELTA")
        else:
            volatile_kv_block = self.format_entity_kv(active_kv, title="ACTIVE_MEMORY_KV")

        if policy == CachePlacementPolicy.TRAILING_STATE:
            deque_dicts = [m.to_llm_dict() for m in selected_msgs]
            stable_prefix = static_prefix + deque_dicts
            final_messages = list(stable_prefix)
            if volatile_kv_block is not None:
                final_messages.append(volatile_kv_block)
        else:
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

        return stable_prefix, final_messages

    def assemble(
        self,
        system_prompt: str,
        frozen_summaries: list[FrozenSummaryBlock],
        active_messages: list[Message],
        active_entities: dict[str, EntityRecord],
        budget: ContextBudget,
        pinned_epoch_entities: dict[str, EntityRecord] | None = None,
        externalized_upto_epoch: int = 0,
    ) -> AssembledPrompt:
        input_budget = budget.input_budget_tokens
        policy = budget.placement_policy
        system_msg = {"role": "system", "content": system_prompt}

        externalized_epochs = [b for b in frozen_summaries if b.epoch_id <= externalized_upto_epoch]
        visible_epochs = [b for b in frozen_summaries if b.epoch_id > externalized_upto_epoch]
        selected_msgs = list(active_messages)
        cur_active_kv = dict(active_entities)
        use_epoch_pinned = policy == CachePlacementPolicy.EPOCH_PINNED
        cur_base_kv = dict(pinned_epoch_entities or {}) if use_epoch_pinned else {}

        include_pointer = bool(externalized_epochs)
        dropped_seqs: list[int] = []
        dropped_kv_keys: list[str] = []
        degraded = False

        def build_current() -> tuple[list[dict[str, str]], list[dict[str, str]], int]:
            ptr = self.format_externalized_pointer(externalized_epochs) if include_pointer else None
            sp, fm = self._compose_parts(
                system_msg=system_msg,
                pointer_msg=ptr,
                visible_epochs=visible_epochs,
                selected_msgs=selected_msgs,
                use_epoch_pinned=use_epoch_pinned,
                base_kv=cur_base_kv,
                active_kv=cur_active_kv,
                policy=policy,
            )
            return sp, fm, self._count_list(fm)

        stable_prefix, final_messages, total_tokens = build_current()

        # Step 1: Externalize oldest visible frozen summaries into the compact SQLite pointer stub
        # so long-horizon sessions NEVER exceed hard budget silently.
        if total_tokens > input_budget and visible_epochs:
            while visible_epochs and total_tokens > input_budget:
                externalized_epochs.append(visible_epochs.pop(0))
                include_pointer = True
                stable_prefix, final_messages, total_tokens = build_current()

        # Step 2: Hard-budget graceful degradation for active deque (never drop the latest message)
        while len(selected_msgs) > 1 and total_tokens > input_budget:
            dropped = selected_msgs.pop(0)
            dropped_seqs.append(dropped.seq)
            degraded = True
            stable_prefix, final_messages, total_tokens = build_current()

        # Step 3: Drop pointer stub under extreme pressure (raw epochs remain in SQLite)
        if total_tokens > input_budget and include_pointer:
            include_pointer = False
            degraded = True
            stable_prefix, final_messages, total_tokens = build_current()

        # Step 4: Trim non-pinned KV facts (oldest source_seq first), preserving ALL pinned constraints
        if total_tokens > input_budget:
            non_pinned_keys = [
                k for k, _ in sorted(
                    ((k, v) for k, v in cur_active_kv.items() if not v.pinned),
                    key=lambda item: (item[1].source_seq, item[0]),
                )
            ]
            for key in non_pinned_keys:
                if total_tokens <= input_budget:
                    break
                cur_active_kv.pop(key, None)
                cur_base_kv.pop(key, None)
                dropped_kv_keys.append(key)
                degraded = True
                stable_prefix, final_messages, total_tokens = build_current()

        # Step 5: Under EPOCH_PINNED, collapse pinned KV into a single block before failing
        if total_tokens > input_budget and use_epoch_pinned:
            # Drop any stale non-pinned entries that lived only in base_kv
            stale_base = [k for k, v in cur_base_kv.items() if (not v.pinned) or (k not in cur_active_kv)]
            if stale_base:
                for k in stale_base:
                    cur_base_kv.pop(k, None)
                degraded = True
            use_epoch_pinned = False
            cur_base_kv = {}
            stable_prefix, final_messages, total_tokens = build_current()

        # Step 6: Fail explicitly when mandatory minimum context itself exceeds budget
        sys_tokens = self._tok.count_message(system_msg["role"], system_msg["content"])
        pinned_only = {k: v for k, v in active_entities.items() if v.pinned}
        pinned_msg = self.format_entity_kv(pinned_only, title="ACTIVE_MEMORY_KV")
        pinned_tokens = (
            self._tok.count_message(pinned_msg["role"], pinned_msg["content"]) if pinned_msg else 0
        )
        latest_tokens = selected_msgs[-1].tokens if selected_msgs else 0
        mandatory_tokens = sys_tokens + pinned_tokens + latest_tokens

        if total_tokens > input_budget:
            raise ContextBudgetExceededError(
                f"Mandatory context ({mandatory_tokens} est. tokens) exceeds input budget ({input_budget} tokens; "
                f"hard_max={budget.hard_max_tokens}, output_reserve={budget.output_reserve_tokens}). "
                f"Reduce system prompt, pinned constraints, or oversized latest input.",
                mandatory_tokens=mandatory_tokens,
                input_budget=input_budget,
                breakdown={
                    "system": sys_tokens,
                    "pinned_kv": pinned_tokens,
                    "latest_message": latest_tokens,
                    "total_assembled": total_tokens,
                },
            )

        stable_tokens = self._count_list(stable_prefix)

        return AssembledPrompt(
            messages=final_messages,
            total_tokens=total_tokens,
            stable_prefix_messages=stable_prefix,
            stable_prefix_tokens=stable_tokens,
            stable_prefix_hash=self.hash_messages(stable_prefix),
            volatile_tail_tokens=total_tokens - stable_tokens,
            degraded=degraded,
            dropped_turn_seqs=dropped_seqs,
            dropped_kv_keys=dropped_kv_keys,
            externalized_epoch_ids=[b.epoch_id for b in externalized_epochs],
            active_kv_count=len(cur_active_kv),
            frozen_epoch_count=len(frozen_summaries),
            input_budget_tokens=input_budget,
            mandatory_tokens=mandatory_tokens,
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
