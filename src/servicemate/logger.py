"""Thread-safe, PII-redacting JSONL execution logger."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from servicemate.models import utc_now_iso

SENSITIVE_KEYS = frozenset({
    "name",
    "full_name",
    "customer_name",
    "email",
    "phone",
    "mobile",
    "personal_details",
    "preference_value",
    "api_key",
    "authorization",
    "secret",
})

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{7,}\d)(?!\w)")


def _sanitize_text(text: str, redact_terms: list[str] | None = None) -> str:
    """Redact emails, phone numbers, and explicit PII terms from free text."""
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    if redact_terms:
        for term in redact_terms:
            if term and len(term.strip()) >= 2:
                pattern = re.compile(re.escape(term.strip()), re.IGNORECASE)
                cleaned = pattern.sub("[REDACTED_PII]", cleaned)
    return cleaned


def sanitize_for_log(value: Any, redact_terms: list[str] | None = None) -> Any:
    """Recursively strip or redact personal details before writing to log files."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if str(k).lower() in SENSITIVE_KEYS:
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = sanitize_for_log(v, redact_terms=redact_terms)
        return sanitized
    if isinstance(value, list):
        return [sanitize_for_log(item, redact_terms=redact_terms) for item in value]
    if isinstance(value, str):
        return _sanitize_text(value, redact_terms=redact_terms)
    return value


class JsonlLogger:
    """Appends structured, PII-safe execution records to a JSONL file."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        redact_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Write one sanitized JSONL line and return the written record."""
        record = {
            "timestamp": utc_now_iso(),
            "event_type": event_type,
            "payload": sanitize_for_log(payload, redact_terms=redact_terms),
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record
