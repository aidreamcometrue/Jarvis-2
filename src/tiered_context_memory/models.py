from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]
FactCategory = Literal["constraint", "preference", "entity", "goal"]


class CachePlacementPolicy(str, Enum):
    """Controls where the live Entity/Preference KV block is placed relative to the prompt prefix.

    - BEFORE_LATEST_USER:
        [System] -> [Frozen Epoch Summaries] -> [Prior Deque Turns] -> [Volatile KV] -> [Latest User]
        Preserves strict `role="user"` at the tail while keeping 100% prefix stability for all prior turns.
    - TRAILING_STATE:
        [System] -> [Frozen Epoch Summaries] -> [All Deque Turns incl. Latest User] -> [Volatile KV]
        Maximizes prefix hit rate (even the latest user message stays inside the append-only prefix).
    - EPOCH_PINNED:
        [System] -> [Frozen Epoch Summaries] -> [Epoch-Pinned KV Snapshot] -> [Prior Deque Turns] -> [Delta KV?] -> [Latest User]
        Pins stable facts into the cached prefix on each compaction epoch and only emits a tiny tail delta if KV mutates mid-epoch.
    """

    BEFORE_LATEST_USER = "before_latest_user"
    TRAILING_STATE = "trailing_state"
    EPOCH_PINNED = "epoch_pinned"


@dataclass(slots=True)
class Message:
    seq: int
    role: Role
    content: str
    tokens: int
    created_at: float
    metadata: dict[str, Any] = field(default_factory=dict)
    offloaded_blob_id: str | None = None

    def to_llm_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class FrozenSummaryBlock:
    """Append-only immutable summary checkpoint produced by a single compaction epoch."""

    epoch_id: int
    start_seq: int
    end_seq: int
    summary_text: str
    tokens: int
    created_at: float


@dataclass(slots=True)
class EntityRecord:
    """Structured KV state entry for critical constraints, preferences, and entities."""

    key: str
    value: str
    category: FactCategory = "entity"
    pinned: bool = False
    version: int = 1
    confidence: float = 1.0
    source_seq: int = 0
    updated_at: float = 0.0
    ttl_turns: int | None = None  # None = never decays


class ContextBudgetExceededError(ValueError):
    """Raised when mandatory context (system + pinned KV + latest message) cannot fit within hard budget."""

    def __init__(
        self,
        message: str,
        *,
        mandatory_tokens: int,
        input_budget: int,
        breakdown: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.mandatory_tokens = mandatory_tokens
        self.input_budget = input_budget
        self.breakdown = breakdown or {}


@dataclass(slots=True)
class ContextBudget:
    """Hysteresis token budget to avoid per-turn compaction and prefix-cache thrashing."""

    hard_max_tokens: int = 4096
    high_watermark_tokens: int = 3200
    low_watermark_tokens: int = 1800
    min_recent_turns: int = 4
    min_compact_batch: int = 2
    max_single_message_tokens: int = 1000
    kv_reserve_tokens: int = 400
    output_reserve_tokens: int = 0
    summary_budget_ratio: float = 0.45
    placement_policy: CachePlacementPolicy = CachePlacementPolicy.BEFORE_LATEST_USER

    def __post_init__(self) -> None:
        if not (0 < self.low_watermark_tokens < self.high_watermark_tokens <= self.hard_max_tokens):
            raise ValueError(
                "Budget must satisfy 0 < low_watermark_tokens < high_watermark_tokens <= hard_max_tokens"
            )
        if self.min_recent_turns < 1:
            raise ValueError("min_recent_turns must be >= 1")
        if self.min_compact_batch < 1:
            raise ValueError("min_compact_batch must be >= 1")
        if not (0 <= self.output_reserve_tokens < self.hard_max_tokens):
            raise ValueError("output_reserve_tokens must satisfy 0 <= output_reserve_tokens < hard_max_tokens")
        if not (0.0 < self.summary_budget_ratio <= 0.8):
            raise ValueError("summary_budget_ratio must satisfy 0.0 < summary_budget_ratio <= 0.8")

    @property
    def input_budget_tokens(self) -> int:
        return self.hard_max_tokens - self.output_reserve_tokens

    @property
    def max_summary_tokens(self) -> int:
        return max(1, int(self.input_budget_tokens * self.summary_budget_ratio))

    @property
    def low_summary_tokens(self) -> int:
        return max(0, self.max_summary_tokens // 2)


@dataclass(slots=True)
class AssembledPrompt:
    """Prompt payload plus exact prefix-cache boundary metadata."""

    messages: list[dict[str, str]]
    total_tokens: int
    stable_prefix_messages: list[dict[str, str]]
    stable_prefix_tokens: int
    stable_prefix_hash: str
    volatile_tail_tokens: int
    degraded: bool = False
    dropped_turn_seqs: list[int] = field(default_factory=list)
    dropped_kv_keys: list[str] = field(default_factory=list)
    externalized_epoch_ids: list[int] = field(default_factory=list)
    active_kv_count: int = 0
    frozen_epoch_count: int = 0
    input_budget_tokens: int = 0
    mandatory_tokens: int = 0


@dataclass(slots=True)
class CompactionStats:
    triggered: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped_single_flight: int = 0
    last_error: str | None = None


@dataclass(slots=True)
class CacheHitReport:
    turn_index: int
    total_tokens: int
    cached_tokens: int
    hit_rate: float
    prefix_hash: str
