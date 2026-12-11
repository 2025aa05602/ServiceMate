"""Prompting strategies, strict JSON validation, and error recovery (Task 2)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from servicemate.llm_client import GenerationConfig, LLMClient
from servicemate.logger import JsonlLogger
from servicemate.models import (
    VALID_PRIORITIES,
    VALID_TICKET_CATEGORIES,
    VALID_TICKET_STATUSES,
    ValidationError,
    require_non_empty_str,
    validate_booking_window,
    validate_choice,
    validate_iso_date,
    validate_positive_int,
)

ALLOWED_INTENTS = frozenset({
    "facility_action",
    "final_answer",
    "clarify",
    "confirm",
    "cancel_confirm",
    "memory_query",
    "memory_forget",
    "out_of_scope",
    "faq",
})

ALLOWED_ACTIONS = frozenset({
    "check_room_availability",
    "book_room",
    "cancel_booking",
    "raise_maintenance_ticket",
    "update_ticket_status",
    "list_my_requests",
})

MUTATING_ACTIONS = frozenset({
    "book_room",
    "cancel_booking",
    "raise_maintenance_ticket",
    "update_ticket_status",
})

REQUIRED_ACTION_FIELDS: dict[str, tuple[str, ...]] = {
    "check_room_availability": ("booking_date", "start_time", "end_time"),
    "book_room": ("room_id", "booking_date", "start_time", "end_time", "purpose"),
    "cancel_booking": ("booking_id",),
    "raise_maintenance_ticket": ("location", "category", "description"),
    "update_ticket_status": ("ticket_id", "new_status"),
    "list_my_requests": (),
}

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"

FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": "Book a room tomorrow morning.",
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "thought": "Missing date, start_time, end_time, room_id, and purpose.",
            "intent": "clarify",
            "action": None,
            "args": {},
            "missing_fields": ["booking_date", "start_time", "end_time", "room_id", "purpose"],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "Sure—what date, start/end time, room (or capacity), and purpose should I use?",
        }),
    },
    {
        "role": "user",
        "content": "Check rooms for 2026-12-20 10:00-11:00 for 4 people, also raise an AC ticket in Block A Floor 3.",
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "thought": "Two asks: check availability first, keep ticket creation in secondary_requests.",
            "intent": "facility_action",
            "action": "check_room_availability",
            "args": {"booking_date": "2026-12-20", "start_time": "10:00", "end_time": "11:00", "min_capacity": 4},
            "missing_fields": [],
            "secondary_requests": ["raise_maintenance_ticket in Block A Floor 3 (AC/hvac)"],
            "needs_confirmation": False,
            "reply": "Checking available rooms for 2026-12-20 10:00-11:00 first, then I will help with your AC ticket.",
        }),
    },
    {
        "role": "user",
        "content": "Book R201 on 2026-12-22 10:00-11:00 for Sprint Sync.",
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "thought": "Mutating action with all fields present; must set needs_confirmation=true.",
            "intent": "facility_action",
            "action": "book_room",
            "args": {"room_id": "R201", "booking_date": "2026-12-22", "start_time": "10:00", "end_time": "11:00", "purpose": "Sprint Sync", "attendees": 1},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": True,
            "reply": "Please confirm booking R201 on 2026-12-22 10:00-11:00 for Sprint Sync.",
        }),
    },
    {
        "role": "user",
        "content": "Order coffee to my desk.",
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "thought": "Not an Office Facilities Desk task.",
            "intent": "out_of_scope",
            "action": None,
            "args": {},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "I can only assist with Office Facilities Desk requests (rooms and maintenance tickets).",
        }),
    },
]

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class OutputValidationError(ValueError):
    """Raised when LLM output fails JSON format or domain-rule validation."""


@dataclass(frozen=True)
class AgentTurnOutput:
    """Validated structured turn decision produced by the LLM."""

    thought: str
    intent: str
    action: str | None
    args: dict[str, Any]
    missing_fields: list[str]
    secondary_requests: list[str]
    needs_confirmation: bool
    reply: str


@dataclass(frozen=True)
class StructuredCallResult:
    """Result of calling the LLM with structured validation and recovery."""

    output: AgentTurnOutput
    valid: bool
    recovered: bool
    attempts: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_latency_ms: float
    errors: list[str]


def load_system_prompt(version: str = "v2", prompts_dir: str | Path | None = None) -> str:
    """Load versioned system prompt text from a separate file (Task 2a)."""
    base = Path(prompts_dir) if prompts_dir is not None else DEFAULT_PROMPTS_DIR
    path = base / f"system_{version}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"System prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def generation_config_for_turn(turn_type: str = "extraction") -> GenerationConfig:
    """Return recommended generation settings by turn type (Task 2d)."""
    if turn_type in ("extraction", "tool_call", "repair"):
        return GenerationConfig(temperature=0.0, max_tokens=300, top_p=1.0, json_mode=True)
    if turn_type in ("reply", "faq"):
        return GenerationConfig(temperature=0.2, max_tokens=350, top_p=0.95)
    raise ValueError(f"Unknown turn_type '{turn_type}'.")


def build_prompt_messages(
    system_prompt: str,
    user_message: str,
    strategy: str = "zero_shot",
    context_messages: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages for zero_shot, few_shot, or step_by_step prompting (Task 2b)."""
    if strategy not in ("zero_shot", "few_shot", "step_by_step"):
        raise ValueError(f"Unsupported prompting strategy '{strategy}'.")

    sys_text = system_prompt
    if strategy == "step_by_step":
        sys_text += (
            "\nThink step by step inside 'thought': (1) identify intent, "
            "(2) check required fields, (3) detect extra requests, (4) verify rules before choosing action."
        )

    messages: list[dict[str, str]] = [{"role": "system", "content": sys_text}]
    if strategy == "few_shot":
        messages.extend(FEW_SHOT_EXAMPLES)
    if context_messages:
        messages.extend(context_messages)
    messages.append({"role": "user", "content": user_message})
    return messages


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse a single JSON object from raw LLM output."""
    text = (raw_text or "").strip()
    if not text:
        raise OutputValidationError("LLM returned empty output.")

    fence_match = _FENCE_RE.search(text)
    candidate = fence_match.group(1).strip() if fence_match else text
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Invalid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise OutputValidationError("Top-level JSON value must be an object.")
    return parsed


def _validate_str_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise OutputValidationError(f"'{field_name}' must be a list of strings.")
    return [x.strip() for x in value if x.strip()]


def _validate_action_args(action: str, args: dict[str, Any]) -> None:
    required = REQUIRED_ACTION_FIELDS[action]
    missing = [f for f in required if args.get(f) in (None, "")]
    if missing:
        raise OutputValidationError(
            f"Action '{action}' requires arg(s): {', '.join(missing)}. "
            "Supply them from the user request if present; otherwise use intent='clarify' and action=null."
        )
    try:
        if "booking_date" in args and args["booking_date"] is not None:
            validate_iso_date(args["booking_date"], "booking_date")
        if "start_time" in args and "end_time" in args:
            validate_booking_window(args["start_time"], args["end_time"])
        if "attendees" in args and args["attendees"] is not None:
            validate_positive_int(args["attendees"], "attendees", minimum=1)
        if "min_capacity" in args and args["min_capacity"] is not None:
            validate_positive_int(args["min_capacity"], "min_capacity", minimum=1)
        if "category" in args and args["category"] is not None:
            validate_choice(args["category"], VALID_TICKET_CATEGORIES, "category")
        if "priority" in args and args["priority"] is not None:
            validate_choice(args["priority"], VALID_PRIORITIES, "priority")
        if "new_status" in args and args["new_status"] is not None:
            validate_choice(args["new_status"], VALID_TICKET_STATUSES, "new_status")
        if "room_id" in args and args["room_id"] is not None:
            require_non_empty_str(args["room_id"], "room_id", max_len=20)
        if "booking_id" in args and args["booking_id"] is not None:
            require_non_empty_str(args["booking_id"], "booking_id", max_len=40)
        if "ticket_id" in args and args["ticket_id"] is not None:
            require_non_empty_str(args["ticket_id"], "ticket_id", max_len=40)
    except ValidationError as exc:
        raise OutputValidationError(f"Business rule violation in args: {exc}") from exc


def validate_agent_output(raw_text: str) -> AgentTurnOutput:
    """Validate structured JSON format and Office Facilities domain rules (Task 2c)."""
    data = extract_json_object(raw_text)
    required_keys = (
        "thought",
        "intent",
        "action",
        "args",
        "missing_fields",
        "secondary_requests",
        "needs_confirmation",
        "reply",
    )
    missing_keys = [k for k in required_keys if k not in data]
    if missing_keys:
        raise OutputValidationError(f"Missing required JSON key(s): {', '.join(missing_keys)}.")

    if not isinstance(data["thought"], str):
        raise OutputValidationError("'thought' must be a string.")
    if not isinstance(data["intent"], str) or data["intent"] not in ALLOWED_INTENTS:
        raise OutputValidationError(f"'intent' must be one of {sorted(ALLOWED_INTENTS)}.")

    intent = data["intent"]
    action = data["action"]
    if action is not None:
        if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
            raise OutputValidationError(f"'action' must be null or one of {sorted(ALLOWED_ACTIONS)}.")

    args = data["args"]
    if not isinstance(args, dict):
        raise OutputValidationError("'args' must be a JSON object.")

    missing_fields = _validate_str_list(data["missing_fields"], "missing_fields")
    secondary_requests = _validate_str_list(data["secondary_requests"], "secondary_requests")

    if not isinstance(data["needs_confirmation"], bool):
        raise OutputValidationError("'needs_confirmation' must be a boolean.")
    needs_confirmation = data["needs_confirmation"]

    if not isinstance(data["reply"], str) or not data["reply"].strip():
        raise OutputValidationError("'reply' must be a non-empty string.")

    if intent == "facility_action":
        if action is None:
            raise OutputValidationError("'action' cannot be null when intent='facility_action'.")
        _validate_action_args(action, args)
        if action in MUTATING_ACTIONS and not needs_confirmation:
            raise OutputValidationError(
                f"Mutating action '{action}' must have needs_confirmation=true before execution."
            )
    elif intent in ("out_of_scope", "clarify", "final_answer", "faq") and action is not None:
        raise OutputValidationError(f"'action' must be null when intent='{intent}'.")

    return AgentTurnOutput(
        thought=data["thought"].strip(),
        intent=intent,
        action=action,
        args=args,
        missing_fields=missing_fields,
        secondary_requests=secondary_requests,
        needs_confirmation=needs_confirmation,
        reply=data["reply"].strip(),
    )


def request_structured_output_with_recovery(
    client: LLMClient,
    messages: list[dict[str, str]],
    model: str | None = None,
    gen_config: GenerationConfig | None = None,
    max_retries: int = 1,
    logger: JsonlLogger | None = None,
    redact_terms: list[str] | None = None,
    response_reserve_tokens: int = 400,
) -> StructuredCallResult:
    """Call LLM, validate output, and attempt automated repair on failure (Task 2c)."""
    current_messages = list(messages)
    cfg = gen_config or generation_config_for_turn("extraction")
    errors: list[str] = []
    total_prompt = 0
    total_completion = 0
    total_latency = 0.0

    for attempt in range(1, max_retries + 2):
        resp = client.chat(
            current_messages,
            model=model,
            gen_config=cfg if attempt == 1 else generation_config_for_turn("repair"),
            redact_terms=redact_terms,
            response_reserve_tokens=response_reserve_tokens,
        )
        total_prompt += resp.prompt_tokens
        total_completion += resp.completion_tokens
        total_latency += resp.latency_ms

        if not resp.ok:
            errors.append(f"LLM transport error: {resp.error}")
            break

        try:
            validated = validate_agent_output(resp.content)
            recovered = attempt > 1
            if logger is not None:
                logger.log_event(
                    "output_validation",
                    {"valid": True, "recovered": recovered, "attempts": attempt, "errors": errors},
                    redact_terms=redact_terms,
                )
            return StructuredCallResult(
                output=validated,
                valid=True,
                recovered=recovered,
                attempts=attempt,
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_latency_ms=total_latency,
                errors=errors,
            )
        except OutputValidationError as exc:
            err_msg = str(exc)
            errors.append(err_msg)
            if attempt <= max_retries:
                current_messages.append({"role": "assistant", "content": resp.content})
                current_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON failed validation: {err_msg} "
                            "Return ONLY one corrected JSON object matching all rules."
                        ),
                    }
                )

    if logger is not None:
        logger.log_event(
            "output_validation",
            {"valid": False, "recovered": False, "attempts": max(1, len(errors)), "errors": errors},
            redact_terms=redact_terms,
        )

    fallback = AgentTurnOutput(
        thought="Structured output validation failed; falling back to safe clarification.",
        intent="clarify",
        action=None,
        args={},
        missing_fields=[],
        secondary_requests=[],
        needs_confirmation=False,
        reply="I couldn't process that cleanly. Could you rephrase with the date, time, room, or ticket location?",
    )
    return StructuredCallResult(
        output=fallback,
        valid=False,
        recovered=False,
        attempts=max(1, len(errors)),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_latency_ms=total_latency,
        errors=errors,
    )
