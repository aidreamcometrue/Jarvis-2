from __future__ import annotations

import math
import re
from typing import Protocol


class TokenCounter(Protocol):
    def count_text(self, text: str) -> int: ...

    def count_message(self, role: str, content: str) -> int: ...


class HeuristicTokenCounter:
    """Fast, deterministic, zero-dependency CJK + ASCII token estimator.

    Approximates BPE tokenization:
    - CJK characters ~ 1.0–1.2 tokens each
    - ASCII words/punctuation ~ 1 token per 4 chars
    - Per-message framing overhead = 4 tokens
    """

    _CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        cjk_chars = len(self._CJK_RE.findall(text))
        non_cjk_chars = len(text) - cjk_chars
        non_cjk_tokens = math.ceil(non_cjk_chars / 4) if non_cjk_chars > 0 else 0
        return max(1, cjk_chars + non_cjk_tokens)

    def count_message(self, role: str, content: str) -> int:
        return 4 + self.count_text(role) + self.count_text(content)


class TiktokenCounter:
    """Optional exact OpenAI BPE counter when `tiktoken` is installed."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken  # type: ignore[import-not-found]

        self._enc = tiktoken.get_encoding(encoding_name)

    def count_text(self, text: str) -> int:
        return len(self._enc.encode(text)) if text else 0

    def count_message(self, role: str, content: str) -> int:
        return 4 + self.count_text(role) + self.count_text(content)
