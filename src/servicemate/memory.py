"""Short-term conversation state and persistent long-term memory (Task 4)."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from servicemate.llm_client import estimate_tokens
from servicemate.logger import JsonlLogger
from servicemate.models import ValidationError, require_non_empty_str, utc_now_iso, validate_choice, validate_iso_date

MEMORY_TYPES = ("preference", "episodic", "fact")
SHORT_TERM_STRATEGIES = ("sliding_window", "token_capped_summary")
MEMORY_RETRIEVAL_STRATEGIES = ("hybrid", "recency")
_WORD_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class ConversationState:
    """Short-term conversation state kept outside the LLM in SQLite (Task 4a)."""

    session_id: str
    customer_id: str
    session_date: str
    active_intent: str | None = None
    slots: dict[str, Any] = field(default_factory=dict)
    pending_confirmation_id: str | None = None
    pending_secondary: list[str] = field(default_factory=list)
    pending_memory: dict[str, Any] = field(default_factory=dict)
    status: str = "active"


def _ensure_customer(conn: sqlite3.Connection, customer_id: str) -> str:
    cid = require_non_empty_str(customer_id, "customer_id", max_len=40)
    row = conn.execute("SELECT customer_id FROM customers WHERE customer_id = ?", (cid,)).fetchone()
    if row is None:
        raise ValidationError(f"Unknown customer_id '{cid}'.")
    return cid


def get_or_create_state(
    conn: sqlite3.Connection,
    session_id: str,
    customer_id: str,
    session_date: str | None = None,
) -> ConversationState:
    """Load persisted conversation state or create a new one (enforcing customer isolation)."""
    sid = require_non_empty_str(session_id, "session_id", max_len=80)
    cid = _ensure_customer(conn, customer_id)
    iso_date = validate_iso_date(session_date, "session_date") if session_date else date.today().isoformat()

    row = conn.execute("SELECT * FROM conversation_states WHERE session_id = ?", (sid,)).fetchone()
    if row is not None:
        if row["customer_id"] != cid:
            raise ValidationError("Access denied: session belongs to another customer.")
        return ConversationState(
            session_id=str(row["session_id"]),
            customer_id=str(row["customer_id"]),
            session_date=str(row["session_date"]),
            active_intent=row["active_intent"],
            slots=json.loads(row["slots_json"]),
            pending_confirmation_id=row["pending_confirmation_id"],
            pending_secondary=json.loads(row["pending_secondary_json"]),
            pending_memory=json.loads(row["pending_memory_json"]),
            status=str(row["status"]),
        )

    state = ConversationState(session_id=sid, customer_id=cid, session_date=iso_date)
    conn.execute(
        """
        INSERT INTO conversation_states
        (session_id, customer_id, session_date, active_intent, slots_json,
         pending_confirmation_id, pending_secondary_json, pending_memory_json, status, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            state.session_id,
            state.customer_id,
            state.session_date,
            state.active_intent,
            json.dumps(state.slots),
            state.pending_confirmation_id,
            json.dumps(state.pending_secondary),
            json.dumps(state.pending_memory),
            state.status,
            utc_now_iso(),
        ),
    )
    conn.commit()
    return state


def save_state(conn: sqlite3.Connection, state: ConversationState) -> None:
    """Persist short-term conversation state to SQLite."""
    conn.execute(
        """
        UPDATE conversation_states
        SET session_date = ?, active_intent = ?, slots_json = ?,
            pending_confirmation_id = ?, pending_secondary_json = ?,
            pending_memory_json = ?, status = ?, updated_at = ?
        WHERE session_id = ? AND customer_id = ?
        """,
        (
            state.session_date,
            state.active_intent,
            json.dumps(state.slots, sort_keys=True),
            state.pending_confirmation_id,
            json.dumps(state.pending_secondary),
            json.dumps(state.pending_memory, sort_keys=True),
            state.status,
            utc_now_iso(),
            state.session_id,
            state.customer_id,
        ),
    )
    conn.commit()


def format_state_summary(state: ConversationState) -> str:
    """Format compact state summary for prompt injection."""
    parts = [f"session_date={state.session_date}"]
    if state.active_intent:
        parts.append(f"intent={state.active_intent}")
    if state.slots:
        parts.append(f"slots={json.dumps(state.slots, sort_keys=True)}")
    if state.pending_confirmation_id:
        parts.append(f"pending_confirmation_id={state.pending_confirmation_id}")
    if state.pending_secondary:
        parts.append(f"pending_secondary={json.dumps(state.pending_secondary)}")
    if state.pending_memory:
        parts.append(f"pending_preference_consent_key={state.pending_memory.get('mem_key', '')}")
    return " | ".join(parts)


def append_message(
    conn: sqlite3.Connection,
    session_id: str,
    customer_id: str,
    role: str,
    content: str,
) -> int:
    """Append a short-term message to SQLite and return its estimated token count."""
    clean_role = validate_choice(role, ("user", "assistant", "system"), "role")
    clean_content = require_non_empty_str(content, "content", max_len=12000)
    state = get_or_create_state(conn, session_id, customer_id)
    tokens = estimate_tokens(clean_content)
    conn.execute(
        """
        INSERT INTO session_messages (session_id, customer_id, role, content, token_count, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (state.session_id, state.customer_id, clean_role, clean_content, tokens, utc_now_iso()),
    )
    conn.commit()
    return tokens


def get_short_term_history(
    conn: sqlite3.Connection,
    session_id: str,
    customer_id: str,
    strategy: str = "sliding_window",
    window_turns: int = 3,
    max_history_tokens: int = 600,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Retrieve short-term history using one of two comparable strategies (Task 4b)."""
    if strategy not in SHORT_TERM_STRATEGIES:
        raise ValidationError(f"Unsupported short-term strategy '{strategy}'.")
    state = get_or_create_state(conn, session_id, customer_id)
    rows = conn.execute(
        """
        SELECT role, content, token_count
        FROM session_messages
        WHERE session_id = ? AND customer_id = ?
        ORDER BY message_id ASC
        """,
        (state.session_id, state.customer_id),
    ).fetchall()

    all_msgs = [{"role": str(r["role"]), "content": str(r["content"]), "tokens": int(r["token_count"])} for r in rows]
    total_count = len(all_msgs)

    if strategy == "sliding_window":
        max_msgs = max(1, window_turns * 2)
        recent = all_msgs[-max_msgs:]
        kept: list[dict[str, str]] = []
        used_tokens = 0
        for msg in reversed(recent):
            if kept and used_tokens + msg["tokens"] > max_history_tokens:
                break
            kept.append({"role": msg["role"], "content": msg["content"]})
            used_tokens += msg["tokens"]
        kept.reverse()
        dropped = total_count - len(kept)
        return kept, {
            "strategy": strategy,
            "total_messages": total_count,
            "kept_messages": len(kept),
            "forgotten_messages": dropped,
            "history_tokens": used_tokens,
        }

    # token_capped_summary: keep last 2 messages verbatim, compact older user/assistant highlights
    verbatim_tail = all_msgs[-2:] if total_count >= 2 else all_msgs
    older = all_msgs[:-2] if total_count > 2 else []
    selected: list[dict[str, str]] = []
    if older:
        snippets = [f"{m['role'][0].upper()}: {m['content'][:60]}" for m in older[-4:]]
        summary_text = "Earlier turns summary: " + " ; ".join(snippets)
        selected.append({"role": "system", "content": summary_text})
    for m in verbatim_tail:
        selected.append({"role": m["role"], "content": m["content"]})
    used_tokens = sum(estimate_tokens(m["content"]) for m in selected)
    return selected, {
        "strategy": strategy,
        "total_messages": total_count,
        "kept_messages": len(verbatim_tail),
        "summarized_messages": len(older),
        "forgotten_messages": max(0, len(older) - 4),
        "history_tokens": used_tokens,
    }


def save_memory(
    conn: sqlite3.Connection,
    customer_id: str,
    memory_type: str,
    mem_key: str,
    mem_value: str,
    session_date: str,
    salience: float = 1.0,
    consent_given: bool = True,
    logger: JsonlLogger | None = None,
) -> dict[str, Any]:
    """Store or replace a long-term memory item for customer_id (Tasks 4c & 4d)."""
    cid = _ensure_customer(conn, customer_id)
    m_type = validate_choice(memory_type, MEMORY_TYPES, "memory_type")
    key = require_non_empty_str(mem_key, "mem_key", max_len=80).lower()
    val = require_non_empty_str(mem_value, "mem_value", max_len=300)
    iso_date = validate_iso_date(session_date, "session_date")
    if m_type == "preference" and not consent_given:
        raise ValidationError("Explicit customer consent is required before saving personal preferences.")

    existing = conn.execute(
        "SELECT memory_id, mem_value FROM long_term_memories WHERE customer_id = ? AND mem_key = ?",
        (cid, key),
    ).fetchone()
    now = utc_now_iso()
    if existing is not None:
        mem_id = str(existing["memory_id"])
        action = "replaced"
        conn.execute(
            """
            UPDATE long_term_memories
            SET memory_type = ?, mem_value = ?, session_date = ?, salience = ?, consent_given = ?, updated_at = ?
            WHERE memory_id = ? AND customer_id = ?
            """,
            (m_type, val, iso_date, float(salience), 1 if consent_given else 0, now, mem_id, cid),
        )
    else:
        mem_id = f"MEM-{uuid.uuid4().hex[:8].upper()}"
        action = "created"
        conn.execute(
            """
            INSERT INTO long_term_memories
            (memory_id, customer_id, memory_type, mem_key, mem_value, session_date, salience, consent_given, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (mem_id, cid, m_type, key, val, iso_date, float(salience), 1 if consent_given else 0, now),
        )
    conn.commit()

    if logger is not None:
        # Task 4d: never log personal preference values
        logger.log_event(
            "memory_write",
            {
                "customer_id": cid,
                "memory_id": mem_id,
                "memory_type": m_type,
                "mem_key": key,
                "action": action,
                "session_date": iso_date,
            },
        )
    return {
        "memory_id": mem_id,
        "customer_id": cid,
        "memory_type": m_type,
        "mem_key": key,
        "mem_value": val,
        "session_date": iso_date,
        "action": action,
    }


def stage_preference_consent(
    conn: sqlite3.Connection,
    state: ConversationState,
    mem_key: str,
    mem_value: str,
) -> None:
    """Stage a preference awaiting explicit customer consent before saving (Task 4d)."""
    state.pending_memory = {
        "memory_type": "preference",
        "mem_key": require_non_empty_str(mem_key, "mem_key", max_len=80).lower(),
        "mem_value": require_non_empty_str(mem_value, "mem_value", max_len=300),
    }
    save_state(conn, state)


def resolve_preference_consent(
    conn: sqlite3.Connection,
    state: ConversationState,
    approved: bool,
    logger: JsonlLogger | None = None,
) -> dict[str, Any] | None:
    """Persist or discard a staged preference after the customer answers."""
    pending = dict(state.pending_memory)
    if not pending:
        return None
    state.pending_memory = {}
    save_state(conn, state)
    if not approved:
        return {"saved": False, "mem_key": pending.get("mem_key", "")}
    saved = save_memory(
        conn,
        customer_id=state.customer_id,
        memory_type="preference",
        mem_key=pending["mem_key"],
        mem_value=pending["mem_value"],
        session_date=state.session_date,
        salience=1.2,
        consent_given=True,
        logger=logger,
    )
    return {"saved": True, **saved}


def retrieve_memories(
    conn: sqlite3.Connection,
    customer_id: str,
    query: str = "",
    strategy: str = "hybrid",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve and rank customer-isolated long-term memories (Task 4c)."""
    cid = _ensure_customer(conn, customer_id)
    if strategy not in MEMORY_RETRIEVAL_STRATEGIES:
        raise ValidationError(f"Unsupported memory retrieval strategy '{strategy}'.")

    rows = conn.execute(
        """
        SELECT memory_id, memory_type, mem_key, mem_value, session_date, salience, updated_at
        FROM long_term_memories
        WHERE customer_id = ?
        ORDER BY session_date DESC, updated_at DESC
        """,
        (cid,),
    ).fetchall()

    if not rows:
        return []

    query_tokens = set(_WORD_RE.findall(query.lower()))
    total_rows = len(rows)
    ranked: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        recency_score = (total_rows - idx) / total_rows  # 1.0 for newest
        text_tokens = set(_WORD_RE.findall(f"{r['mem_key']} {r['mem_value']} {r['memory_type']}".lower()))
        overlap = len(query_tokens & text_tokens) if query_tokens else 0
        if strategy == "recency":
            score = recency_score
        else:
            score = round((overlap * 2.0) + float(r["salience"]) + recency_score, 4)
        ranked.append(
            {
                "memory_id": str(r["memory_id"]),
                "memory_type": str(r["memory_type"]),
                "mem_key": str(r["mem_key"]),
                "mem_value": str(r["mem_value"]),
                "session_date": str(r["session_date"]),
                "salience": float(r["salience"]),
                "score": score,
            }
        )

    if strategy == "hybrid":
        ranked.sort(key=lambda item: (item["score"], item["session_date"]), reverse=True)
    return ranked[:limit]


def what_do_you_remember(conn: sqlite3.Connection, customer_id: str) -> list[dict[str, Any]]:
    """Truthfully return all long-term memories stored for customer_id (Task 4d)."""
    cid = _ensure_customer(conn, customer_id)
    rows = conn.execute(
        """
        SELECT memory_id, memory_type, mem_key, mem_value, session_date
        FROM long_term_memories
        WHERE customer_id = ?
        ORDER BY session_date DESC, mem_key ASC
        """,
        (cid,),
    ).fetchall()
    return [dict(r) for r in rows]


def forget_memory(
    conn: sqlite3.Connection,
    customer_id: str,
    target: str,
    logger: JsonlLogger | None = None,
) -> dict[str, int]:
    """Delete matching memory across long-term memory, session messages, and saved state (Task 4c)."""
    cid = _ensure_customer(conn, customer_id)
    cleaned_target = require_non_empty_str(target, "target", max_len=120).lower()
    wipe_all = cleaned_target in ("*", "all", "everything")

    if wipe_all:
        cur_mem = conn.execute("DELETE FROM long_term_memories WHERE customer_id = ?", (cid,))
        cur_msg = conn.execute("DELETE FROM session_messages WHERE customer_id = ?", (cid,))
        cur_st = conn.execute(
            """
            UPDATE conversation_states
            SET slots_json = '{}', pending_memory_json = '{}', pending_secondary_json = '[]', updated_at = ?
            WHERE customer_id = ?
            """,
            (utc_now_iso(), cid),
        )
        deleted_memories = cur_mem.rowcount
        deleted_messages = cur_msg.rowcount
        updated_states = cur_st.rowcount
    else:
        like_pat = f"%{cleaned_target}%"
        cur_mem = conn.execute(
            """
            DELETE FROM long_term_memories
            WHERE customer_id = ? AND (LOWER(mem_key) = ? OR LOWER(mem_value) LIKE ?)
            """,
            (cid, cleaned_target, like_pat),
        )
        cur_msg = conn.execute(
            """
            DELETE FROM session_messages
            WHERE customer_id = ? AND LOWER(content) LIKE ?
            """,
            (cid, like_pat),
        )
        deleted_memories = cur_mem.rowcount
        deleted_messages = cur_msg.rowcount
        updated_states = 0
        state_rows = conn.execute(
            "SELECT session_id, slots_json, pending_memory_json, pending_secondary_json FROM conversation_states WHERE customer_id = ?",
            (cid,),
        ).fetchall()
        for s_row in state_rows:
            slots = json.loads(s_row["slots_json"])
            p_mem = json.loads(s_row["pending_memory_json"])
            p_sec = json.loads(s_row["pending_secondary_json"])
            changed = False

            new_slots = {
                k: v for k, v in slots.items()
                if cleaned_target not in str(k).lower() and cleaned_target not in str(v).lower()
            }
            if len(new_slots) != len(slots):
                changed = True
            if p_mem and (
                cleaned_target in str(p_mem.get("mem_key", "")).lower()
                or cleaned_target in str(p_mem.get("mem_value", "")).lower()
            ):
                p_mem = {}
                changed = True
            new_sec = [s for s in p_sec if cleaned_target not in s.lower()]
            if len(new_sec) != len(p_sec):
                changed = True

            if changed:
                updated_states += 1
                conn.execute(
                    """
                    UPDATE conversation_states
                    SET slots_json = ?, pending_memory_json = ?, pending_secondary_json = ?, updated_at = ?
                    WHERE session_id = ? AND customer_id = ?
                    """,
                    (json.dumps(new_slots), json.dumps(p_mem), json.dumps(new_sec), utc_now_iso(), s_row["session_id"], cid),
                )

    conn.commit()
    counts = {
        "deleted_long_term": deleted_memories,
        "deleted_messages": deleted_messages,
        "scrubbed_states": updated_states,
    }
    if logger is not None:
        logger.log_event("memory_forget", {"customer_id": cid, **counts})
    return counts
