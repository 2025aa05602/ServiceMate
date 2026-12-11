"""Domain dataclasses and explicit input/business validation helpers."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any


class ValidationError(ValueError):
    """Raised when tool input or domain business validation fails."""


VALID_PRIORITIES = ("low", "medium", "high")
VALID_TICKET_CATEGORIES = ("hvac", "electrical", "plumbing", "cleaning", "it_av", "access_badge", "general")
VALID_TICKET_STATUSES = ("open", "in_progress", "resolved", "cancelled")
OPERATING_START_MINUTES = 8 * 60   # 08:00
OPERATING_END_MINUTES = 20 * 60    # 20:00
_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def require_non_empty_str(value: Any, field_name: str, max_len: int = 250) -> str:
    """Validate that a field is a non-empty string within max_len."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"'{field_name}' must be a non-empty string.")
    cleaned = value.strip()
    if len(cleaned) > max_len:
        raise ValidationError(f"'{field_name}' exceeds maximum length of {max_len} characters.")
    return cleaned


def validate_iso_date(value: Any, field_name: str = "booking_date") -> str:
    """Validate YYYY-MM-DD date format and return normalized ISO date string."""
    raw = require_non_empty_str(value, field_name, max_len=10)
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise ValidationError(f"'{field_name}' must be a valid YYYY-MM-DD date.") from exc
    return parsed.isoformat()


def parse_hhmm_minutes(value: Any, field_name: str) -> tuple[str, int]:
    """Validate HH:MM 24-hour time string and return (HH:MM, minutes_since_midnight)."""
    raw = require_non_empty_str(value, field_name, max_len=5)
    match = _TIME_RE.match(raw)
    if not match:
        raise ValidationError(f"'{field_name}' must be in HH:MM 24-hour format.")
    minutes = int(match.group(1)) * 60 + int(match.group(2))
    return raw, minutes


def validate_booking_window(start_time: Any, end_time: Any) -> tuple[str, str]:
    """Validate start/end times are ordered and within office hours (08:00-20:00)."""
    start_str, start_min = parse_hhmm_minutes(start_time, "start_time")
    end_str, end_min = parse_hhmm_minutes(end_time, "end_time")
    if start_min >= end_min:
        raise ValidationError("'end_time' must be strictly after 'start_time'.")
    if start_min < OPERATING_START_MINUTES or end_min > OPERATING_END_MINUTES:
        raise ValidationError("Room bookings are only allowed during office hours (08:00-20:00).")
    return start_str, end_str


def validate_choice(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    """Validate value belongs to a fixed lowercase set of choices."""
    cleaned = require_non_empty_str(value, field_name, max_len=50).lower()
    if cleaned not in allowed:
        raise ValidationError(f"'{field_name}' must be one of: {', '.join(allowed)}.")
    return cleaned


def validate_positive_int(value: Any, field_name: str, minimum: int = 1) -> int:
    """Validate integer value >= minimum (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"'{field_name}' must be an integer >= {minimum}.")
    return value


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format (Python 3.10+ compatible)."""
    from datetime import timezone
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class ToolResult:
    """Standard result envelope returned by all domain tools."""

    ok: bool
    status: str
    message: str
    data: dict[str, Any] = field(default_factory=dict)
    verified: bool = False
    deduplicated: bool = False
    confirmation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert result into a JSON-serializable dictionary."""
        return asdict(self)
