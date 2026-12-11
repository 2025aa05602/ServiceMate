"""SQLite persistence layer and synthetic Office Facilities Desk seed data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from servicemate.models import utc_now_iso

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    department TEXT NOT NULL,
    building TEXT NOT NULL,
    floor INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS rooms (
    room_id TEXT PRIMARY KEY,
    room_name TEXT NOT NULL,
    building TEXT NOT NULL,
    floor INTEGER NOT NULL,
    capacity INTEGER NOT NULL,
    has_av INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS room_bookings (
    booking_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    room_id TEXT NOT NULL,
    booking_date TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    purpose TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (room_id) REFERENCES rooms(room_id)
);

CREATE TABLE IF NOT EXISTS maintenance_tickets (
    ticket_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    location TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS pending_confirmations (
    confirmation_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS idempotency_records (
    idempotency_key TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (idempotency_key, customer_id, action),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS conversation_states (
    session_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    active_intent TEXT,
    slots_json TEXT NOT NULL,
    pending_confirmation_id TEXT,
    pending_secondary_json TEXT NOT NULL,
    pending_memory_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS session_messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES conversation_states(session_id),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS long_term_memories (
    memory_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    mem_key TEXT NOT NULL,
    mem_value TEXT NOT NULL,
    session_date TEXT NOT NULL,
    salience REAL NOT NULL DEFAULT 1.0,
    consent_given INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    UNIQUE (customer_id, mem_key),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE INDEX IF NOT EXISTS idx_bookings_room_date
    ON room_bookings(room_id, booking_date, status);
CREATE INDEX IF NOT EXISTS idx_bookings_customer
    ON room_bookings(customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_customer
    ON maintenance_tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_messages_session
    ON session_messages(session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_memories_customer
    ON long_term_memories(customer_id, session_date);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes if they do not already exist."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def seed_db(conn: sqlite3.Connection) -> None:
    """Idempotently populate synthetic Office Facilities Desk records."""
    now = utc_now_iso()
    customers = [
        ("C001", "Aarav Mehta", "aarav.mehta@example.local", "Engineering", "Block A", 3),
        ("C002", "Priya Nair", "priya.nair@example.local", "Operations", "Block B", 2),
        ("C003", "Rohan Kulkarni", "rohan.kulkarni@example.local", "Finance", "Block A", 1),
    ]
    rooms = [
        ("R101", "Oak Pod", "Block A", 1, 4, 1),
        ("R201", "Cedar Boardroom", "Block A", 2, 10, 1),
        ("R202", "Pine Huddle", "Block B", 2, 6, 0),
        ("R301", "Maple Auditorium", "Block B", 3, 24, 1),
    ]
    bookings = [
        ("BK-1001", "C001", "R101", "2026-12-15", "10:00", "11:00", "Sprint sync", "confirmed", now, now),
        ("BK-1002", "C002", "R201", "2026-12-15", "14:00", "15:00", "Vendor review", "confirmed", now, now),
    ]
    tickets = [
        ("TK-1001", "C001", "Block A, Floor 3, Desk 12", "hvac", "AC cooling weak near window", "medium", "open", now, now),
        ("TK-1002", "C002", "Block B, Floor 2, Room R202", "it_av", "HDMI cable missing on wall port", "low", "in_progress", now, now),
    ]

    conn.executemany(
        "INSERT OR IGNORE INTO customers (customer_id, full_name, email, department, building, floor) VALUES (?, ?, ?, ?, ?, ?)",
        customers,
    )
    conn.executemany(
        "INSERT OR IGNORE INTO rooms (room_id, room_name, building, floor, capacity, has_av) VALUES (?, ?, ?, ?, ?, ?)",
        rooms,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO room_bookings
        (booking_id, customer_id, room_id, booking_date, start_time, end_time, purpose, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        bookings,
    )
    conn.executemany(
        """
        INSERT OR IGNORE INTO maintenance_tickets
        (ticket_id, customer_id, location, category, description, priority, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        tickets,
    )
    conn.commit()
