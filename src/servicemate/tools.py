"""LLM-independent Office Facilities Desk business tools.

All functions enforce:
- Customer-level data isolation
- Explicit input and domain business-rule validation
- Explicit user confirmation before any database mutation
- Idempotency key deduplication for mutations
- SQLite read-back verification before claiming success
- PII-safe JSONL execution logging
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from typing import Any, Callable

from servicemate.logger import JsonlLogger
from servicemate.models import (
    VALID_PRIORITIES,
    VALID_TICKET_CATEGORIES,
    VALID_TICKET_STATUSES,
    ToolResult,
    ValidationError,
    require_non_empty_str,
    utc_now_iso,
    validate_booking_window,
    validate_choice,
    validate_iso_date,
    validate_positive_int,
)

_TERMINAL_TICKET_STATUSES = frozenset({"resolved", "cancelled"})


def _payload_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get_customer_row(conn: sqlite3.Connection, customer_id: str) -> sqlite3.Row:
    cid = require_non_empty_str(customer_id, "customer_id", max_len=40)
    row = conn.execute(
        "SELECT customer_id, full_name, email, department, building, floor FROM customers WHERE customer_id = ?",
        (cid,),
    ).fetchone()
    if row is None:
        raise ValidationError(f"Unknown customer_id '{cid}'.")
    return row


def _redact_terms_for_customer(customer: sqlite3.Row) -> list[str]:
    return [str(customer["full_name"]), str(customer["email"])]


def _log_tool(
    logger: JsonlLogger | None,
    customer: sqlite3.Row | None,
    tool_name: str,
    args: dict[str, Any],
    result: ToolResult,
) -> None:
    if logger is None:
        return
    redact_terms = _redact_terms_for_customer(customer) if customer is not None else None
    logger.log_event(
        event_type="tool_call",
        payload={
            "tool": tool_name,
            "customer_id": customer["customer_id"] if customer is not None else None,
            "args": args,
            "ok": result.ok,
            "status": result.status,
            "verified": result.verified,
            "deduplicated": result.deduplicated,
        },
        redact_terms=redact_terms,
    )


def _check_idempotency(
    conn: sqlite3.Connection,
    customer_id: str,
    action: str,
    idempotency_key: str,
    p_hash: str,
) -> ToolResult | None:
    row = conn.execute(
        """
        SELECT payload_hash, result_json
        FROM idempotency_records
        WHERE idempotency_key = ? AND customer_id = ? AND action = ?
        """,
        (idempotency_key, customer_id, action),
    ).fetchone()
    if row is None:
        return None
    if row["payload_hash"] != p_hash:
        raise ValidationError(
            f"Idempotency key '{idempotency_key}' was already used with different parameters."
        )
    stored = json.loads(row["result_json"])
    return ToolResult(
        ok=bool(stored["ok"]),
        status=str(stored["status"]),
        message=str(stored["message"]),
        data=dict(stored.get("data", {})),
        verified=bool(stored.get("verified", False)),
        deduplicated=True,
        confirmation_id=stored.get("confirmation_id"),
    )


def _run_confirmed_mutation(
    conn: sqlite3.Connection,
    customer: sqlite3.Row,
    action: str,
    payload: dict[str, Any],
    prepare: Callable[[], tuple[ToolResult | None, str]],
    idempotency_key: str,
    confirmation_id: str | None,
    apply_and_verify: Callable[[], ToolResult],
    logger: JsonlLogger | None,
) -> ToolResult:
    """Shared idempotency, business-rule, confirmation, transaction, and logging gate."""
    customer_id = str(customer["customer_id"])
    key = require_non_empty_str(idempotency_key, "idempotency_key", max_len=100)
    p_hash = _payload_hash(payload)

    cached = _check_idempotency(conn, customer_id, action, key, p_hash)
    if cached is not None:
        _log_tool(logger, customer, action, payload, cached)
        return cached

    failure, summary = prepare()
    if failure is not None:
        _log_tool(logger, customer, action, payload, failure)
        return failure

    now = utc_now_iso()
    if confirmation_id is None:
        new_conf_id = f"CF-{uuid.uuid4().hex[:8]}"
        conn.execute(
            """
            INSERT INTO pending_confirmations
            (confirmation_id, customer_id, action, payload_json, payload_hash, summary, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (new_conf_id, customer_id, action, json.dumps(payload, sort_keys=True), p_hash, summary, now, now),
        )
        conn.commit()
        result = ToolResult(
            ok=False,
            status="confirmation_required",
            message=f"Confirmation required before executing {action}: {summary}",
            data={"action": action, "summary": summary},
            verified=False,
            confirmation_id=new_conf_id,
        )
        _log_tool(logger, customer, action, payload, result)
        return result

    conf_id = require_non_empty_str(confirmation_id, "confirmation_id", max_len=40)
    conf_row = conn.execute(
        "SELECT * FROM pending_confirmations WHERE confirmation_id = ?",
        (conf_id,),
    ).fetchone()
    if conf_row is None:
        result = ToolResult(ok=False, status="not_found", message=f"Confirmation '{conf_id}' not found.")
        _log_tool(logger, customer, action, payload, result)
        return result
    if conf_row["customer_id"] != customer_id:
        result = ToolResult(
            ok=False,
            status="forbidden",
            message="Access denied: confirmation belongs to another customer.",
        )
        _log_tool(logger, customer, action, payload, result)
        return result
    if conf_row["action"] != action or conf_row["payload_hash"] != p_hash:
        result = ToolResult(
            ok=False,
            status="validation_error",
            message="Confirmation parameters do not match the requested operation.",
        )
        _log_tool(logger, customer, action, payload, result)
        return result
    if conf_row["status"] == "pending":
        result = ToolResult(
            ok=False,
            status="confirmation_required",
            message=f"Confirmation '{conf_id}' is still pending user approval.",
            data={"action": action, "summary": str(conf_row["summary"])},
            confirmation_id=conf_id,
        )
        _log_tool(logger, customer, action, payload, result)
        return result
    if conf_row["status"] != "confirmed":
        result = ToolResult(
            ok=False,
            status="invalid_state",
            message=f"Confirmation '{conf_id}' cannot be executed from status '{conf_row['status']}'.",
            confirmation_id=conf_id,
        )
        _log_tool(logger, customer, action, payload, result)
        return result

    result = apply_and_verify()
    if result.ok and result.verified:
        conn.execute(
            "UPDATE pending_confirmations SET status = 'executed', updated_at = ? WHERE confirmation_id = ?",
            (utc_now_iso(), conf_id),
        )
        conn.execute(
            """
            INSERT INTO idempotency_records
            (idempotency_key, customer_id, action, payload_hash, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (key, customer_id, action, p_hash, json.dumps(result.to_dict()), utc_now_iso()),
        )
        conn.commit()
    else:
        conn.rollback()

    _log_tool(logger, customer, action, payload, result)
    return result


def _transition_pending_confirmation(
    conn: sqlite3.Connection,
    customer_id: str,
    confirmation_id: str,
    allowed_from: tuple[str, ...],
    target_status: str,
    tool_name: str,
    logger: JsonlLogger | None,
) -> ToolResult:
    """Shared lookup, ownership check, status transition, and read-back verification."""
    customer = _get_customer_row(conn, customer_id)
    conf_id = require_non_empty_str(confirmation_id, "confirmation_id", max_len=40)
    row = conn.execute("SELECT * FROM pending_confirmations WHERE confirmation_id = ?", (conf_id,)).fetchone()
    if row is None:
        result = ToolResult(ok=False, status="not_found", message=f"Confirmation '{conf_id}' not found.")
        _log_tool(logger, customer, tool_name, {"confirmation_id": conf_id}, result)
        return result
    if row["customer_id"] != customer["customer_id"]:
        result = ToolResult(ok=False, status="forbidden", message="Access denied: belongs to another customer.")
        _log_tool(logger, customer, tool_name, {"confirmation_id": conf_id}, result)
        return result
    if row["status"] not in allowed_from:
        result = ToolResult(
            ok=False,
            status="invalid_state",
            message=f"Confirmation '{conf_id}' cannot transition from status '{row['status']}' to '{target_status}'.",
            confirmation_id=conf_id,
        )
        _log_tool(logger, customer, tool_name, {"confirmation_id": conf_id}, result)
        return result

    conn.execute(
        "UPDATE pending_confirmations SET status = ?, updated_at = ? WHERE confirmation_id = ?",
        (target_status, utc_now_iso(), conf_id),
    )
    conn.commit()
    verified_row = conn.execute(
        "SELECT status, action, payload_json FROM pending_confirmations WHERE confirmation_id = ?",
        (conf_id,),
    ).fetchone()
    verified = verified_row is not None and verified_row["status"] == target_status
    data = (
        {"action": str(verified_row["action"]), "payload": json.loads(verified_row["payload_json"])}
        if (verified and target_status == "confirmed" and verified_row is not None)
        else {}
    )
    verb = "approved" if target_status == "confirmed" else "cancelled"
    result = ToolResult(
        ok=verified,
        status=target_status if verified else "verification_failed",
        message=f"Confirmation '{conf_id}' {verb}." if verified else f"Failed to verify {target_status}.",
        data=data,
        verified=verified,
        confirmation_id=conf_id,
    )
    _log_tool(logger, customer, tool_name, {"confirmation_id": conf_id}, result)
    return result


def confirm_pending_action(
    conn: sqlite3.Connection,
    customer_id: str,
    confirmation_id: str,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Record explicit customer approval for a pending confirmation."""
    return _transition_pending_confirmation(
        conn, customer_id, confirmation_id, ("pending",), "confirmed", "confirm_pending_action", logger
    )


def cancel_pending_action(
    conn: sqlite3.Connection,
    customer_id: str,
    confirmation_id: str,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Cancel a pending confirmation so it cannot be executed later."""
    return _transition_pending_confirmation(
        conn, customer_id, confirmation_id, ("pending", "confirmed"), "cancelled", "cancel_pending_action", logger
    )


def check_room_availability(
    conn: sqlite3.Connection,
    customer_id: str,
    booking_date: str,
    start_time: str,
    end_time: str,
    min_capacity: int = 1,
    building: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """List rooms available for a requested date, time slot, and minimum capacity."""
    customer = _get_customer_row(conn, customer_id)
    iso_date = validate_iso_date(booking_date, "booking_date")
    start_str, end_str = validate_booking_window(start_time, end_time)
    cap = validate_positive_int(min_capacity, "min_capacity", minimum=1)

    query = """
        SELECT r.room_id, r.room_name, r.building, r.floor, r.capacity, r.has_av
        FROM rooms r
        WHERE r.capacity >= ?
          AND NOT EXISTS (
              SELECT 1 FROM room_bookings b
              WHERE b.room_id = r.room_id
                AND b.booking_date = ?
                AND b.status = 'confirmed'
                AND b.start_time < ?
                AND b.end_time > ?
          )
    """
    params: list[Any] = [cap, iso_date, end_str, start_str]
    if building is not None and building.strip():
        query += " AND LOWER(r.building) = LOWER(?)"
        params.append(building.strip())
    query += " ORDER BY r.capacity ASC, r.room_id ASC"

    rows = conn.execute(query, params).fetchall()
    rooms = [
        {
            "room_id": row["room_id"],
            "room_name": row["room_name"],
            "building": row["building"],
            "floor": row["floor"],
            "capacity": row["capacity"],
            "has_av": bool(row["has_av"]),
        }
        for row in rows
    ]
    result = ToolResult(
        ok=True,
        status="success",
        message=f"Found {len(rooms)} available room(s) on {iso_date} from {start_str} to {end_str}.",
        data={"rooms": rooms, "booking_date": iso_date, "start_time": start_str, "end_time": end_str},
        verified=True,
    )
    _log_tool(
        logger,
        customer,
        "check_room_availability",
        {"booking_date": iso_date, "start_time": start_str, "end_time": end_str, "min_capacity": cap},
        result,
    )
    return result


def list_my_requests(
    conn: sqlite3.Connection,
    customer_id: str,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Return only the authenticated customer's room bookings and maintenance tickets."""
    customer = _get_customer_row(conn, customer_id)
    cid = str(customer["customer_id"])

    bookings = [
        dict(row)
        for row in conn.execute(
            """
            SELECT booking_id, room_id, booking_date, start_time, end_time, purpose, status
            FROM room_bookings
            WHERE customer_id = ?
            ORDER BY booking_date ASC, start_time ASC
            """,
            (cid,),
        ).fetchall()
    ]
    tickets = [
        dict(row)
        for row in conn.execute(
            """
            SELECT ticket_id, location, category, description, priority, status
            FROM maintenance_tickets
            WHERE customer_id = ?
            ORDER BY created_at DESC
            """,
            (cid,),
        ).fetchall()
    ]
    pending = [
        {
            "confirmation_id": row["confirmation_id"],
            "action": row["action"],
            "summary": row["summary"],
            "status": row["status"],
        }
        for row in conn.execute(
            """
            SELECT confirmation_id, action, summary, status
            FROM pending_confirmations
            WHERE customer_id = ? AND status IN ('pending', 'confirmed')
            ORDER BY created_at DESC
            """,
            (cid,),
        ).fetchall()
    ]
    result = ToolResult(
        ok=True,
        status="success",
        message=f"Retrieved {len(bookings)} booking(s) and {len(tickets)} ticket(s).",
        data={"bookings": bookings, "tickets": tickets, "pending_confirmations": pending},
        verified=True,
    )
    _log_tool(logger, customer, "list_my_requests", {}, result)
    return result


def book_room(
    conn: sqlite3.Connection,
    customer_id: str,
    room_id: str,
    booking_date: str,
    start_time: str,
    end_time: str,
    purpose: str,
    idempotency_key: str,
    attendees: int = 1,
    confirmation_id: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Book a meeting room after business-rule checks, confirmation, and read-back verification."""
    customer = _get_customer_row(conn, customer_id)
    rid = require_non_empty_str(room_id, "room_id", max_len=20).upper()
    iso_date = validate_iso_date(booking_date, "booking_date")
    start_str, end_str = validate_booking_window(start_time, end_time)
    clean_purpose = require_non_empty_str(purpose, "purpose", max_len=150)
    count = validate_positive_int(attendees, "attendees", minimum=1)

    payload = {
        "room_id": rid,
        "booking_date": iso_date,
        "start_time": start_str,
        "end_time": end_str,
        "purpose": clean_purpose,
        "attendees": count,
    }

    def _prepare() -> tuple[ToolResult | None, str]:
        room = conn.execute("SELECT * FROM rooms WHERE room_id = ?", (rid,)).fetchone()
        if room is None:
            return ToolResult(ok=False, status="not_found", message=f"Room '{rid}' does not exist."), ""
        if count > int(room["capacity"]):
            return (
                ToolResult(
                    ok=False,
                    status="business_rule_refused",
                    message=f"Room '{rid}' ({room['room_name']}) capacity is {room['capacity']}, cannot seat {count}.",
                ),
                "",
            )
        overlap = conn.execute(
            """
            SELECT booking_id FROM room_bookings
            WHERE room_id = ? AND booking_date = ? AND status = 'confirmed'
              AND start_time < ? AND end_time > ?
            """,
            (rid, iso_date, end_str, start_str),
        ).fetchone()
        if overlap is not None:
            return (
                ToolResult(
                    ok=False,
                    status="business_rule_refused",
                    message=f"Room '{rid}' is already booked on {iso_date} during {start_str}-{end_str}.",
                ),
                "",
            )
        summary = f"Book {rid} ({room['room_name']}) on {iso_date} from {start_str} to {end_str} for '{clean_purpose}'"
        return None, summary

    def _apply() -> ToolResult:
        booking_id = f"BK-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO room_bookings
            (booking_id, customer_id, room_id, booking_date, start_time, end_time, purpose, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?)
            """,
            (booking_id, str(customer["customer_id"]), rid, iso_date, start_str, end_str, clean_purpose, now, now),
        )
        verified_row = conn.execute(
            "SELECT * FROM room_bookings WHERE booking_id = ? AND customer_id = ?",
            (booking_id, str(customer["customer_id"])),
        ).fetchone()
        if verified_row is None or verified_row["status"] != "confirmed":
            return ToolResult(ok=False, status="verification_failed", message="Booking write verification failed.")
        return ToolResult(
            ok=True,
            status="booked",
            message=f"Room {rid} booked for {iso_date} {start_str}-{end_str} (ID: {booking_id}).",
            data={
                "booking_id": booking_id,
                "room_id": rid,
                "booking_date": iso_date,
                "start_time": start_str,
                "end_time": end_str,
                "status": "confirmed",
            },
            verified=True,
            confirmation_id=confirmation_id,
        )

    return _run_confirmed_mutation(
        conn, customer, "book_room", payload, _prepare, idempotency_key, confirmation_id, _apply, logger
    )


def cancel_booking(
    conn: sqlite3.Connection,
    customer_id: str,
    booking_id: str,
    idempotency_key: str,
    confirmation_id: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Cancel an existing room booking owned by customer_id after confirmation."""
    customer = _get_customer_row(conn, customer_id)
    bid = require_non_empty_str(booking_id, "booking_id", max_len=40).upper()
    payload = {"booking_id": bid}

    def _prepare() -> tuple[ToolResult | None, str]:
        row = conn.execute("SELECT * FROM room_bookings WHERE booking_id = ?", (bid,)).fetchone()
        if row is None:
            return ToolResult(ok=False, status="not_found", message=f"Booking '{bid}' not found."), ""
        if row["customer_id"] != customer["customer_id"]:
            return (
                ToolResult(
                    ok=False,
                    status="forbidden",
                    message="Access denied: you can only cancel your own bookings.",
                ),
                "",
            )
        if row["status"] == "cancelled":
            return (
                ToolResult(
                    ok=False,
                    status="business_rule_refused",
                    message=f"Booking '{bid}' is already cancelled.",
                ),
                "",
            )
        summary = f"Cancel booking {bid} ({row['room_id']} on {row['booking_date']} {row['start_time']}-{row['end_time']})"
        return None, summary

    def _apply() -> ToolResult:
        conn.execute(
            "UPDATE room_bookings SET status = 'cancelled', updated_at = ? WHERE booking_id = ? AND customer_id = ?",
            (utc_now_iso(), bid, str(customer["customer_id"])),
        )
        verified_row = conn.execute(
            "SELECT status FROM room_bookings WHERE booking_id = ? AND customer_id = ?",
            (bid, str(customer["customer_id"])),
        ).fetchone()
        if verified_row is None or verified_row["status"] != "cancelled":
            return ToolResult(ok=False, status="verification_failed", message="Cancellation verification failed.")
        return ToolResult(
            ok=True,
            status="cancelled",
            message=f"Booking {bid} cancelled.",
            data={"booking_id": bid, "status": "cancelled"},
            verified=True,
            confirmation_id=confirmation_id,
        )

    return _run_confirmed_mutation(
        conn, customer, "cancel_booking", payload, _prepare, idempotency_key, confirmation_id, _apply, logger
    )


def raise_maintenance_ticket(
    conn: sqlite3.Connection,
    customer_id: str,
    location: str,
    category: str,
    description: str,
    idempotency_key: str,
    priority: str = "medium",
    confirmation_id: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Create a facility maintenance ticket after confirmation and verification."""
    customer = _get_customer_row(conn, customer_id)
    clean_loc = require_non_empty_str(location, "location", max_len=120)
    clean_cat = validate_choice(category, VALID_TICKET_CATEGORIES, "category")
    clean_desc = require_non_empty_str(description, "description", max_len=400)
    clean_prio = validate_choice(priority, VALID_PRIORITIES, "priority")

    payload = {
        "location": clean_loc,
        "category": clean_cat,
        "description": clean_desc,
        "priority": clean_prio,
    }
    summary = f"Raise {clean_prio} {clean_cat} ticket at '{clean_loc}': {clean_desc}"

    def _prepare() -> tuple[ToolResult | None, str]:
        return None, summary

    def _apply() -> ToolResult:
        ticket_id = f"TK-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO maintenance_tickets
            (ticket_id, customer_id, location, category, description, priority, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)
            """,
            (ticket_id, str(customer["customer_id"]), clean_loc, clean_cat, clean_desc, clean_prio, now, now),
        )
        verified_row = conn.execute(
            "SELECT * FROM maintenance_tickets WHERE ticket_id = ? AND customer_id = ?",
            (ticket_id, str(customer["customer_id"])),
        ).fetchone()
        if verified_row is None or verified_row["status"] != "open":
            return ToolResult(ok=False, status="verification_failed", message="Ticket write verification failed.")
        return ToolResult(
            ok=True,
            status="created",
            message=f"Maintenance ticket {ticket_id} raised for {clean_loc}.",
            data={
                "ticket_id": ticket_id,
                "location": clean_loc,
                "category": clean_cat,
                "priority": clean_prio,
                "status": "open",
            },
            verified=True,
            confirmation_id=confirmation_id,
        )

    return _run_confirmed_mutation(
        conn,
        customer,
        "raise_maintenance_ticket",
        payload,
        _prepare,
        idempotency_key,
        confirmation_id,
        _apply,
        logger,
    )


def update_ticket_status(
    conn: sqlite3.Connection,
    customer_id: str,
    ticket_id: str,
    new_status: str,
    idempotency_key: str,
    confirmation_id: str | None = None,
    logger: JsonlLogger | None = None,
) -> ToolResult:
    """Update status of an existing ticket owned by customer_id after confirmation."""
    customer = _get_customer_row(conn, customer_id)
    tid = require_non_empty_str(ticket_id, "ticket_id", max_len=40).upper()
    target_status = validate_choice(new_status, VALID_TICKET_STATUSES, "new_status")
    payload = {"ticket_id": tid, "new_status": target_status}

    def _prepare() -> tuple[ToolResult | None, str]:
        row = conn.execute("SELECT * FROM maintenance_tickets WHERE ticket_id = ?", (tid,)).fetchone()
        if row is None:
            return ToolResult(ok=False, status="not_found", message=f"Ticket '{tid}' not found."), ""
        if row["customer_id"] != customer["customer_id"]:
            return (
                ToolResult(
                    ok=False,
                    status="forbidden",
                    message="Access denied: you can only update your own tickets.",
                ),
                "",
            )
        if row["status"] in _TERMINAL_TICKET_STATUSES:
            return (
                ToolResult(
                    ok=False,
                    status="business_rule_refused",
                    message=f"Ticket '{tid}' is already in terminal status '{row['status']}'.",
                ),
                "",
            )
        if row["status"] == target_status:
            return (
                ToolResult(
                    ok=False,
                    status="business_rule_refused",
                    message=f"Ticket '{tid}' is already '{target_status}'.",
                ),
                "",
            )
        summary = f"Update ticket {tid} status from '{row['status']}' to '{target_status}'"
        return None, summary

    def _apply() -> ToolResult:
        conn.execute(
            "UPDATE maintenance_tickets SET status = ?, updated_at = ? WHERE ticket_id = ? AND customer_id = ?",
            (target_status, utc_now_iso(), tid, str(customer["customer_id"])),
        )
        verified_row = conn.execute(
            "SELECT status FROM maintenance_tickets WHERE ticket_id = ? AND customer_id = ?",
            (tid, str(customer["customer_id"])),
        ).fetchone()
        if verified_row is None or verified_row["status"] != target_status:
            return ToolResult(ok=False, status="verification_failed", message="Ticket status verification failed.")
        return ToolResult(
            ok=True,
            status="updated",
            message=f"Ticket {tid} updated to '{target_status}'.",
            data={"ticket_id": tid, "status": target_status},
            verified=True,
            confirmation_id=confirmation_id,
        )

    return _run_confirmed_mutation(
        conn, customer, "update_ticket_status", payload, _prepare, idempotency_key, confirmation_id, _apply, logger
    )
