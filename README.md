# tiered-context-memory

A zero-dependency, **Prompt-Caching-aligned** tiered short-term context memory manager for Personal Agents (Python 3.11+ & SQLite WAL).

Built as the first core runtime module of an Agent Harness — solving **context window overflow**, **sliding-window preference amnesia**, **async compaction races**, and **LLM KV/Prefix Cache thrashing**.

---

## Why Naive Sliding-Window Context Managers Break Prompt Caching

LLM providers (OpenAI, Anthropic, Volcengine Ark / Doubao) cache prompt prefixes sequentially from token `0`. A single byte changed near the top invalidates the entire downstream KV cache:

- **Naive Rolling Summary (Cache Thrashing)**: Evicting 1 turn per request and rewriting a rolling summary string at index 1 changes the prefix on **every single turn** → near-0% history cache hit rate.
- **Top-Injected Mutable KV State**: Putting live-mutating user preferences above conversation history busts the entire cached conversation whenever any preference updates.

### Our Prefix-Stable 4-Zone Architecture

```text
+-------------------------------------------------------------------+
| Zone 0: Immutable System Prompt (+ sorted Tool Schemas)           | <-- 100% Static Prefix
+-------------------------------------------------------------------+
| Zone 1: Append-Only Frozen Summary Checkpoints (Epoch 1, 2, ...)  | <-- Never mutated in-place;
|         Committed in SQLite only at High->Low Watermark batches   |     only appended per epoch
+-------------------------------------------------------------------+
| Zone 2: Active Hot Buffer (collections.deque raw turns)           | <-- Monotonically append-only
|         Zero-latency reads; grows cleanly between compactions     |     across N turns in epoch
+======================= CACHE BOUNDARY ============================+
| Zone 3: Volatile Tail (Canonical sorted Entity/Preference KV)     | <-- Isolated after stable prefix
|         Mutations never invalidate Zones 0 + 1 + 2!               |     (or Epoch-Pinned + Delta)
+-------------------------------------------------------------------+
```

Three configurable `CachePlacementPolicy` modes:
- `BEFORE_LATEST_USER` *(default)*: Keeps strict `role="user"` as the final message while preserving 100% prefix stability across all prior turns.
- `TRAILING_STATE`: Appends the KV state block after the latest turn for maximum prefix hit rate.
- `EPOCH_PINNED`: Pins the KV snapshot into the cached prefix on each compaction epoch and emits only a tiny volatile delta if facts change mid-epoch.

---

## Three-Tier Memory Design

1. **Tier 1 — Hot Buffer (`collections.deque`)**: Keeps recent turns verbatim in memory for zero read latency and prefix stability.
2. **Tier 2 — Async Epoch Summary Layer (`SQLite` `frozen_summaries`)**: Uses **High/Low Watermark Hysteresis** + **Single-Flight Async Lock** so background summarization never blocks new turns, never drops mid-flight messages, and commits atomically.
3. **Tier 3 — Global Entity & Preference KV (`SQLite` `entity_kv` + `entity_history`)**: Tracks pinned constraints (never decay), user preferences, and entities with superseding versioned conflict resolution.

---

## Production Bad Cases Covered by Automated Tests

| # | Bad Case | Protection Mechanism |
|---|---|---|
| 1 | **Prefix Cache Thrashing** | Hysteresis batch compaction + append-only frozen epochs + volatile tail KV isolation |
| 2 | **Sliding-Window Constraint Amnesia** | Pinned hard constraints in Tier 3 KV survive unlimited compaction epochs verbatim |
| 3 | **Entity Contradiction / Stale State** | Versioned KV upsert supersedes old values cleanly and logs audit trail in `entity_history` |
| 4 | **Async Burst Race & Message Loss** | Single-flight compaction lock + monotonic `seq` watermark pop (`seq <= end_seq`) |
| 5 | **Summarizer Timeout / API Failure** | Zero-loss rollback + hard-budget graceful view trimming while protecting KV & latest query |
| 6 | **Giant Tool Output Overflow** | Automatic SQLite blob offloading (`offloaded_blobs`) + deterministic head/tail preview stub |
| 7 | **Process Restart Recovery** | SQLite WAL atomic commits restore frozen epochs, active deque, and KV deterministically |

---

## Quick Start

```python
import asyncio
from tiered_context_memory import ContextBudget, TieredContextManager

async def main() -> None:
    mgr = TieredContextManager(
        session_id="demo_session",
        system_prompt="You are a concise Personal Agent.",
        db_path="memory.db",
        budget=ContextBudget(
            hard_max_tokens=4096,
            high_watermark_tokens=3200,
            low_watermark_tokens=1800,
            min_recent_turns=4,
        ),
    )

    await mgr.add_message("user", "constraint: Always answer in English and keep replies under 3 bullets.")
    await mgr.add_message("assistant", "Understood. I will reply in English in under 3 bullets.")
    await mgr.add_message("user", "Set target_city = Singapore")

    prompt = mgr.build_prompt()
    print(f"Total tokens={prompt.total_tokens}, Stable prefix hash={prompt.stable_prefix_hash}")
    mgr.close()

asyncio.run(main())
```

### Run Tests, Cache Hit-Rate Benchmark & 15-Scenario Golden Eval

```bash
# Run full automated test suite (7 Bad Cases + Cache Benchmark + SSE Runtime + Sandbox + 15-Case Eval)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Run standalone 15-scenario Golden Dataset Eval Scorecard
PYTHONPATH=src python3 -m tiered_context_memory.eval_runner

# Build & run isolated non-root container
docker build -t jarvis-2-runtime . && docker run --rm jarvis-2-runtime
```

---

## v0.3 Long-Horizon Budget Fix & Explicit Overflow Guard

Previously (`50b7751`), `frozen_summaries` accumulated without a prompt cap: in a 64-turn synthetic replay (`hard_max_tokens=1800`), all three tiered layouts first exceeded budget at turn 35 (**30 over-budget turns**, peak `3,443–3,469` est. tokens).

**v0.3 fixes this structurally:**
1. **Bounded Summary Hysteresis + Recoverable Externalization (`externalized_upto_epoch`)**: Caps visible frozen epochs via `summary_budget_ratio` (default `0.45` of `input_budget_tokens`) and batch-externalizes older epochs into a compact SQLite pointer stub (`retrieve_epoch(id)` / `retrieve_turns(start, end)`), persisting the watermark across cold restarts (with idempotent pre-v0.3 SQLite migration).
2. **Reserved Floor & Fail-Loud Mandatory Overflow (`ContextBudgetExceededError`)**: Supports explicit `output_reserve_tokens`, preserves all `pinned` constraints ahead of non-pinned KV/history/pointer trimming, and raises `ContextBudgetExceededError` with token breakdown if mandatory context (`system + pinned_kv + latest_message`) itself cannot fit.

### Verified Before/After (64-Turn Synthetic Control, `hard_max_tokens=1800`, No Provider Calls)

> **Honesty note**: Local token estimates + exact-message adjacent prefix simulator only. Live model quality, compression overhead, provider KV caching behavior, real billing, and latency are **not measured** here.

| Strategy | Warm Reuse (v0.2 → v0.3) | Total Input (v0.2 → v0.3) | Peak Tokens (v0.2 → v0.3) | Over-Budget Turns (v0.2 → v0.3) |
|---|---:|---:|---:|---:|
| `repo_rolling` (baseline) | `2.3%` | `76,300` | `2,303` | `15` |
| `full_history` (unbounded) | `97.0%` | `112,384` | `3,457` | `31` |
| `budget_window` (drop pairs) | `34.4%` | `85,600` | `1,783` | `0` |
| `before_latest_user` | `91.8%` → **`77.6%`** | `112,013` → **`47,116`** | `3,443` → **`1,024`** | `30` → **`0`** |
| `trailing_state` | `92.4%` → **`80.8%`** | `112,013` → **`47,116`** | `3,443` → **`1,024`** | `30` → **`0`** |
| `epoch_pinned` | `91.6%` → **`77.9%`** | `113,128` → **`48,287`** | `3,469` → **`1,050`** | `30` → **`0`** |

*(At 18 turns, all three tiered layouts remain unchanged at `81.3% / 86.1% / 81.3%`, mean `82.9%` vs `7.4%` rolling baseline and `90.0%` raw full history. At 128 turns, all three stay strictly bounded: `warm_reuse = 77.9% / 81.0% / 78.5%`, `peak = 1,024 / 1,024 / 1,050`, `over_budget = 0`.)*

---

## v0.2 Runtime Capabilities (Managed-Agent Architecture)

- **Hand-Brain Separation Sandbox (`sandbox.py`)**: Per-tool risk policies (`read_only` vs `write_or_external` Fail-Closed human approval token), Vault-style secret env stripping, binary allowlist, wall-clock timeout circuit-breaker (`process.kill()`), plus hardened `DockerSandboxExecutor` (`--read-only --network none --pids-limit 64`).
- **Async SSE Stateful Runtime Gateway (`server.py`)**: Zero-dependency `asyncio` HTTP/1.1 + Server-Sent Events endpoint (`POST /v1/sessions/{id}/responses`, `GET /v1/sessions/{id}/state`) emitting structured `tool.approval_required`, `memory.assembled`, `prefix_cache.metrics`, and `response.completed` frames.
- **15-Scenario Golden Dataset Eval Harness (`eval_runner.py`)**: End-to-end automated scorecard verifying bilingual constraint survival, versioned entity conflict resolution, Prefix-Cache hit-rate lift across all 3 placement policies, sandbox guardrails, blob offloading, and SQLite cold-restart determinism.
