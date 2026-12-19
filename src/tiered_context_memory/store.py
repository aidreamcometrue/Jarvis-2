from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from .models import EntityRecord, FactCategory, FrozenSummaryBlock, Message, Role


class SQLiteMemoryStore:
    """Crash-safe SQLite WAL persistence for tiered context memory.

    Tables:
    - sessions: tracks compaction watermark (`compacted_upto_seq`) and epoch counter
    - messages: immutable append-only turn log with monotonic `seq`
    - frozen_summaries: append-only immutable epoch summary checkpoints (prefix-cache safe)
    - entity_kv: current canonical entity/preference/constraint dictionary
    - entity_history: full audit trail when facts are superseded or corrected
    - offloaded_blobs: raw payloads for oversized tool outputs replaced by preview stubs
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    compacted_upto_seq INTEGER NOT NULL DEFAULT 0,
                    last_epoch_id INTEGER NOT NULL DEFAULT 0,
                    last_seq INTEGER NOT NULL DEFAULT 0,
                    externalized_upto_epoch INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    offloaded_blob_id TEXT,
                    PRIMARY KEY (session_id, seq),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS frozen_summaries (
                    session_id TEXT NOT NULL,
                    epoch_id INTEGER NOT NULL,
                    start_seq INTEGER NOT NULL,
                    end_seq INTEGER NOT NULL,
                    summary_text TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (session_id, epoch_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS entity_kv (
                    session_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    category TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    version INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source_seq INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    ttl_turns INTEGER,
                    PRIMARY KEY (session_id, key),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS entity_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    old_value TEXT,
                    new_value TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    source_seq INTEGER NOT NULL,
                    changed_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS offloaded_blobs (
                    blob_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    full_content TEXT NOT NULL,
                    char_length INTEGER NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Lightweight idempotent migration for pre-v0.3 databases
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "externalized_upto_epoch" not in cols:
                self._conn.execute(
                    "ALTER TABLE sessions ADD COLUMN externalized_upto_epoch INTEGER NOT NULL DEFAULT 0"
                )

    def close(self) -> None:
        self._conn.close()

    def ensure_session(self, session_id: str) -> tuple[int, int, int]:
        """Ensure session row exists and return (compacted_upto_seq, last_epoch_id, last_seq)."""
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id, compacted_upto_seq, last_epoch_id, last_seq, externalized_upto_epoch, created_at, updated_at)
                VALUES (?, 0, 0, 0, 0, ?, ?)
                """,
                (session_id, now, now),
            )
        row = self._conn.execute(
            "SELECT compacted_upto_seq, last_epoch_id, last_seq FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row["compacted_upto_seq"]), int(row["last_epoch_id"]), int(row["last_seq"])

    def get_externalized_upto_epoch(self, session_id: str) -> int:
        self.ensure_session(session_id)
        row = self._conn.execute(
            "SELECT externalized_upto_epoch FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row["externalized_upto_epoch"])

    def set_externalized_upto_epoch(self, session_id: str, epoch_id: int) -> None:
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions
                SET externalized_upto_epoch = MAX(externalized_upto_epoch, ?), updated_at = ?
                WHERE session_id = ?
                """,
                (epoch_id, now, session_id),
            )

    def get_frozen_summary(self, session_id: str, epoch_id: int) -> FrozenSummaryBlock | None:
        row = self._conn.execute(
            """
            SELECT epoch_id, start_seq, end_seq, summary_text, tokens, created_at
            FROM frozen_summaries
            WHERE session_id = ? AND epoch_id = ?
            """,
            (session_id, epoch_id),
        ).fetchone()
        if not row:
            return None
        return FrozenSummaryBlock(
            epoch_id=int(row["epoch_id"]),
            start_seq=int(row["start_seq"]),
            end_seq=int(row["end_seq"]),
            summary_text=row["summary_text"],
            tokens=int(row["tokens"]),
            created_at=float(row["created_at"]),
        )

    def load_turns_range(self, session_id: str, start_seq: int, end_seq: int) -> list[Message]:
        """Recover archived raw turns from SQLite even after compaction or summary externalization."""
        rows = self._conn.execute(
            """
            SELECT seq, role, content, tokens, created_at, metadata_json, offloaded_blob_id
            FROM messages
            WHERE session_id = ? AND seq >= ? AND seq <= ?
            ORDER BY seq ASC
            """,
            (session_id, start_seq, end_seq),
        ).fetchall()
        return [
            Message(
                seq=int(r["seq"]),
                role=r["role"],
                content=r["content"],
                tokens=int(r["tokens"]),
                created_at=float(r["created_at"]),
                metadata=json.loads(r["metadata_json"]),
                offloaded_blob_id=r["offloaded_blob_id"],
            )
            for r in rows
        ]

    def append_message(
        self,
        session_id: str,
        role: Role,
        content: str,
        tokens: int,
        metadata: dict | None = None,
        offloaded_blob_id: str | None = None,
    ) -> Message:
        now = time.time()
        meta = metadata or {}
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id, compacted_upto_seq, last_epoch_id, last_seq, created_at, updated_at)
                VALUES (?, 0, 0, 0, ?, ?)
                """,
                (session_id, now, now),
            )
            row = self._conn.execute(
                "SELECT last_seq FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(row["last_seq"]) + 1
            self._conn.execute(
                "UPDATE sessions SET last_seq = ?, updated_at = ? WHERE session_id = ?",
                (next_seq, now, session_id),
            )
            self._conn.execute(
                """
                INSERT INTO messages(session_id, seq, role, content, tokens, created_at, metadata_json, offloaded_blob_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, next_seq, role, content, tokens, now, json.dumps(meta, ensure_ascii=False), offloaded_blob_id),
            )
        return Message(
            seq=next_seq,
            role=role,
            content=content,
            tokens=tokens,
            created_at=now,
            metadata=meta,
            offloaded_blob_id=offloaded_blob_id,
        )

    def save_offloaded_blob(self, session_id: str, seq_hint: int, full_content: str) -> str:
        blob_id = f"blob_{uuid.uuid4().hex[:12]}"
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO offloaded_blobs(blob_id, session_id, seq, full_content, char_length, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (blob_id, session_id, seq_hint, full_content, len(full_content), now),
            )
        return blob_id

    def get_offloaded_blob(self, blob_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT full_content FROM offloaded_blobs WHERE blob_id = ?",
            (blob_id,),
        ).fetchone()
        return str(row["full_content"]) if row else None

    def load_active_messages(self, session_id: str) -> list[Message]:
        compacted_upto, _, _ = self.ensure_session(session_id)
        rows = self._conn.execute(
            """
            SELECT seq, role, content, tokens, created_at, metadata_json, offloaded_blob_id
            FROM messages
            WHERE session_id = ? AND seq > ?
            ORDER BY seq ASC
            """,
            (session_id, compacted_upto),
        ).fetchall()
        return [
            Message(
                seq=int(r["seq"]),
                role=r["role"],
                content=r["content"],
                tokens=int(r["tokens"]),
                created_at=float(r["created_at"]),
                metadata=json.loads(r["metadata_json"]),
                offloaded_blob_id=r["offloaded_blob_id"],
            )
            for r in rows
        ]

    def load_frozen_summaries(self, session_id: str) -> list[FrozenSummaryBlock]:
        rows = self._conn.execute(
            """
            SELECT epoch_id, start_seq, end_seq, summary_text, tokens, created_at
            FROM frozen_summaries
            WHERE session_id = ?
            ORDER BY epoch_id ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            FrozenSummaryBlock(
                epoch_id=int(r["epoch_id"]),
                start_seq=int(r["start_seq"]),
                end_seq=int(r["end_seq"]),
                summary_text=r["summary_text"],
                tokens=int(r["tokens"]),
                created_at=float(r["created_at"]),
            )
            for r in rows
        ]

    def commit_frozen_summary(
        self,
        session_id: str,
        start_seq: int,
        end_seq: int,
        summary_text: str,
        tokens: int,
    ) -> FrozenSummaryBlock:
        """Atomically persist a new append-only frozen summary checkpoint and advance watermark."""
        now = time.time()
        with self._conn:
            row = self._conn.execute(
                "SELECT compacted_upto_seq, last_epoch_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            cur_upto = int(row["compacted_upto_seq"])
            if end_seq <= cur_upto:
                raise ValueError(
                    f"Stale compaction commit: end_seq={end_seq} <= compacted_upto_seq={cur_upto}"
                )
            next_epoch = int(row["last_epoch_id"]) + 1
            self._conn.execute(
                """
                INSERT INTO frozen_summaries(session_id, epoch_id, start_seq, end_seq, summary_text, tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, next_epoch, start_seq, end_seq, summary_text, tokens, now),
            )
            self._conn.execute(
                """
                UPDATE sessions
                SET compacted_upto_seq = ?, last_epoch_id = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (end_seq, next_epoch, now, session_id),
            )
        return FrozenSummaryBlock(
            epoch_id=next_epoch,
            start_seq=start_seq,
            end_seq=end_seq,
            summary_text=summary_text,
            tokens=tokens,
            created_at=now,
        )

    def upsert_entity(
        self,
        session_id: str,
        key: str,
        value: str,
        category: FactCategory = "entity",
        pinned: bool = False,
        confidence: float = 1.0,
        source_seq: int = 0,
        ttl_turns: int | None = None,
    ) -> EntityRecord:
        """Upsert entity/preference/constraint with version increment & superseding audit history."""
        now = time.time()
        self.ensure_session(session_id)
        with self._conn:
            existing = self._conn.execute(
                "SELECT value, version, pinned FROM entity_kv WHERE session_id = ? AND key = ?",
                (session_id, key),
            ).fetchone()
            if existing is None:
                version = 1
                old_value = None
                effective_pinned = pinned or (category == "constraint")
                self._conn.execute(
                    """
                    INSERT INTO entity_kv(session_id, key, value, category, pinned, version, confidence, source_seq, updated_at, ttl_turns)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        key,
                        value,
                        category,
                        1 if effective_pinned else 0,
                        version,
                        confidence,
                        source_seq,
                        now,
                        None if effective_pinned else ttl_turns,
                    ),
                )
            else:
                old_value = str(existing["value"])
                version = int(existing["version"]) + (1 if old_value != value else 0)
                effective_pinned = bool(existing["pinned"]) or pinned or (category == "constraint")
                self._conn.execute(
                    """
                    UPDATE entity_kv
                    SET value = ?, category = ?, pinned = ?, version = ?, confidence = ?, source_seq = ?, updated_at = ?, ttl_turns = ?
                    WHERE session_id = ? AND key = ?
                    """,
                    (
                        value,
                        category,
                        1 if effective_pinned else 0,
                        version,
                        confidence,
                        source_seq,
                        now,
                        None if effective_pinned else ttl_turns,
                        session_id,
                        key,
                    ),
                )

            if old_value != value:
                self._conn.execute(
                    """
                    INSERT INTO entity_history(session_id, key, old_value, new_value, version, source_seq, changed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, key, old_value, value, version, source_seq, now),
                )

        return EntityRecord(
            key=key,
            value=value,
            category=category,
            pinned=effective_pinned,
            version=version,
            confidence=confidence,
            source_seq=source_seq,
            updated_at=now,
            ttl_turns=None if effective_pinned else ttl_turns,
        )

    def load_entities(self, session_id: str) -> dict[str, EntityRecord]:
        rows = self._conn.execute(
            """
            SELECT key, value, category, pinned, version, confidence, source_seq, updated_at, ttl_turns
            FROM entity_kv
            WHERE session_id = ?
            ORDER BY pinned DESC, key ASC
            """,
            (session_id,),
        ).fetchall()
        return {
            str(r["key"]): EntityRecord(
                key=str(r["key"]),
                value=str(r["value"]),
                category=r["category"],
                pinned=bool(r["pinned"]),
                version=int(r["version"]),
                confidence=float(r["confidence"]),
                source_seq=int(r["source_seq"]),
                updated_at=float(r["updated_at"]),
                ttl_turns=int(r["ttl_turns"]) if r["ttl_turns"] is not None else None,
            )
            for r in rows
        }

    def load_entity_history(self, session_id: str, key: str) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT key, old_value, new_value, version, source_seq, changed_at
            FROM entity_history
            WHERE session_id = ? AND key = ?
            ORDER BY id ASC
            """,
            (session_id, key),
        ).fetchall()
        return [dict(r) for r in rows]
