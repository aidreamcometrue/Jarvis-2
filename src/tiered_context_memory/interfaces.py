from __future__ import annotations

import re
from typing import Protocol

from .models import EntityRecord, FactCategory, Message


class Summarizer(Protocol):
    async def summarize(
        self,
        messages: list[Message],
        existing_entities: dict[str, EntityRecord],
    ) -> str: ...


class EntityExtractor(Protocol):
    async def extract(self, message: Message) -> list[tuple[str, str, FactCategory, bool]]:
        """Return list of (key, value, category, pinned) tuples extracted from a message."""
        ...


class ExtractiveSummarizer:
    """Deterministic zero-network summarizer for offline tests, CI, and Golden Dataset evals.

    Replace with an LLM-backed adapter (OpenAI / Ark / Anthropic) in production.
    """

    def __init__(self, max_chars_per_turn: int = 90) -> None:
        self._max_chars = max_chars_per_turn

    async def summarize(
        self,
        messages: list[Message],
        existing_entities: dict[str, EntityRecord],
    ) -> str:
        lines: list[str] = []
        for msg in messages:
            compact = " ".join(msg.content.strip().split())
            if len(compact) > self._max_chars:
                compact = compact[: self._max_chars - 3] + "..."
            lines.append(f"- [{msg.seq}:{msg.role}] {compact}")
        header = f"Epoch summary covering turns #{messages[0].seq}..#{messages[-1].seq} ({len(messages)} msgs):"
        return header + "\n" + "\n".join(lines)


class RuleBasedEntityExtractor:
    """Deterministic bilingual (EN/ZH) extractor for explicit constraints, preferences, and KV facts.

    Supports patterns such as:
    - `[CONSTRAINT] never use Python 2` / `约束: 输出必须用英文`
    - `preference: concise bullet points` / `偏好: 简洁回答`
    - `target_city = Singapore` / `目标城市: 新加坡` / `change target_city to Singapore`
    """

    _PATTERNS: list[tuple[re.Pattern[str], FactCategory, bool]] = [
        (
            re.compile(r"(?:^|\b)(?:constraint|rule|must|约束|红线)\s*[:：=]\s*(.+)", re.IGNORECASE),
            "constraint",
            True,
        ),
        (
            re.compile(r"(?:^|\b)(?:preference|prefer|偏好|风格)\s*[:：=]\s*(.+)", re.IGNORECASE),
            "preference",
            False,
        ),
        (
            re.compile(r"(?:^|\b)(?:goal|目标)\s*[:：=]\s*(.+)", re.IGNORECASE),
            "goal",
            True,
        ),
    ]

    _KV_UPDATE_RE = re.compile(
        r"(?:change|update|set|改为|改成|切换为)?\s*([a-zA-Z_][a-zA-Z0-9_]{1,32})\s*(?:=|to|:|：|为)\s*([^\n;；,.。]+)",
        re.IGNORECASE,
    )

    async def extract(self, message: Message) -> list[tuple[str, str, FactCategory, bool]]:
        if message.role != "user":
            return []

        results: list[tuple[str, str, FactCategory, bool]] = []
        text = message.content.strip()

        for pattern, category, pinned in self._PATTERNS:
            for match in pattern.finditer(text):
                val = match.group(1).strip()
                if val:
                    key = f"{category}_{message.seq}" if category == "constraint" else category
                    results.append((key, val, category, pinned))

        for match in self._KV_UPDATE_RE.finditer(text):
            raw_key = match.group(1).strip().lower()
            if raw_key in {"constraint", "rule", "must", "preference", "prefer", "goal", "http", "https"}:
                continue
            val = match.group(2).strip()
            if val:
                results.append((raw_key, val, "entity", False))

        return results
