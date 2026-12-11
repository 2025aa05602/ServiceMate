"""Provider-agnostic LLM client (pure Python 3.10 stdlib + MockLLMClient)."""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from servicemate.logger import JsonlLogger

if TYPE_CHECKING:
    from servicemate.config import Settings


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate total input tokens across OpenAI-style chat messages."""
    total = 0
    for msg in messages:
        # 4 tokens per message framing overhead + role + content
        total += 4 + estimate_tokens(msg.get("role", "")) + estimate_tokens(msg.get("content", ""))
    return total + 2  # assistant reply priming


@dataclass(frozen=True)
class GenerationConfig:
    """Explicit LLM generation settings per turn type (Task 2d)."""

    temperature: float = 0.0
    max_tokens: int = 350
    top_p: float = 1.0
    reasoning_effort: str | None = None
    json_mode: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0].")


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM completion response with token and latency metrics."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    usage_estimated: bool = False
    ok: bool = True
    error: str | None = None


class LLMClient:
    """Base interface for chat-completion LLM providers."""

    default_model: str = "unknown"

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        gen_config: GenerationConfig | None = None,
        redact_terms: list[str] | None = None,
        response_reserve_tokens: int = 400,
    ) -> LLMResponse:
        raise NotImplementedError


def _cap_generation_config(
    gen_config: GenerationConfig | None,
    response_reserve_tokens: int,
) -> GenerationConfig:
    cfg = gen_config or GenerationConfig()
    if cfg.max_tokens > response_reserve_tokens:
        return GenerationConfig(
            temperature=cfg.temperature,
            max_tokens=response_reserve_tokens,
            top_p=cfg.top_p,
            reasoning_effort=cfg.reasoning_effort,
            json_mode=cfg.json_mode,
        )
    return cfg


def _log_llm_call(
    logger: JsonlLogger | None,
    response: LLMResponse,
    gen_config: GenerationConfig,
    redact_terms: list[str] | None = None,
) -> None:
    if logger is None:
        return
    logger.log_event(
        event_type="llm_call",
        payload={
            "model": response.model,
            "temperature": gen_config.temperature,
            "max_tokens": gen_config.max_tokens,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "total_tokens": response.total_tokens,
            "latency_ms": round(response.latency_ms, 2),
            "usage_estimated": response.usage_estimated,
            "ok": response.ok,
            "error": response.error,
        },
        redact_terms=redact_terms,
    )


class OpenAICompatibleClient(LLMClient):
    """Calls any OpenAI-compatible /chat/completions endpoint via stdlib urllib."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        default_model: str,
        timeout_seconds: int = 30,
        logger: JsonlLogger | None = None,
        default_reasoning_effort: str | None = None,
        max_rate_limit_retries: int = 3,
        rate_limit_backoff_seconds: float = 4.0,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.timeout_seconds = timeout_seconds
        self.logger = logger
        self.default_reasoning_effort = default_reasoning_effort or None
        self.max_rate_limit_retries = max_rate_limit_retries
        self.rate_limit_backoff_seconds = rate_limit_backoff_seconds
        self.min_interval_seconds = min_interval_seconds
        self._last_request_ts = 0.0

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        gen_config: GenerationConfig | None = None,
        redact_terms: list[str] | None = None,
        response_reserve_tokens: int = 400,
    ) -> LLMResponse:
        target_model = model or self.default_model
        cfg = _cap_generation_config(gen_config, response_reserve_tokens)
        est_prompt = estimate_messages_tokens(messages)

        if not self.api_key:
            res = LLMResponse(
                content="",
                model=target_model,
                prompt_tokens=est_prompt,
                completion_tokens=0,
                total_tokens=est_prompt,
                latency_ms=0.0,
                usage_estimated=True,
                ok=False,
                error="Missing LLM_API_KEY in environment.",
            )
            _log_llm_call(self.logger, res, cfg, redact_terms)
            return res

        url = f"{self.base_url}/chat/completions"
        payload_dict: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "top_p": cfg.top_p,
        }
        effort = cfg.reasoning_effort or self.default_reasoning_effort
        if effort:
            payload_dict["reasoning_effort"] = effort
        if cfg.json_mode:
            payload_dict["response_format"] = {"type": "json_object"}
        body = json.dumps(payload_dict).encode("utf-8")
        started = time.perf_counter()
        if self.min_interval_seconds > 0 and self._last_request_ts > 0:
            elapsed = started - self._last_request_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
                started = time.perf_counter()
        res: LLMResponse | None = None
        for attempt in range(self.max_rate_limit_retries + 1):
            self._last_request_ts = time.perf_counter()
            req = urllib.request.Request(
                url,
                data=body,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_data = resp.read().decode("utf-8")
                latency_ms = (time.perf_counter() - started) * 1000.0
                parsed = json.loads(raw_data)
                content = str(parsed["choices"][0]["message"].get("content") or "")
                usage = parsed.get("usage") or {}
                if "prompt_tokens" in usage and "completion_tokens" in usage:
                    prompt_tokens = int(usage["prompt_tokens"])
                    completion_tokens = int(usage["completion_tokens"])
                    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
                    estimated = False
                else:
                    prompt_tokens = est_prompt
                    completion_tokens = estimate_tokens(content)
                    total_tokens = prompt_tokens + completion_tokens
                    estimated = True

                res = LLMResponse(
                    content=content,
                    model=target_model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    usage_estimated=estimated,
                    ok=True,
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 503) and attempt < self.max_rate_limit_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if (retry_after and retry_after.isdigit()) else self.rate_limit_backoff_seconds * (attempt + 1)
                    time.sleep(min(delay, 20.0))
                    continue
                latency_ms = (time.perf_counter() - started) * 1000.0
                err_detail = f"HTTP {exc.code}: {exc.reason}"
                res = LLMResponse(
                    content="",
                    model=target_model,
                    prompt_tokens=est_prompt,
                    completion_tokens=0,
                    total_tokens=est_prompt,
                    latency_ms=latency_ms,
                    usage_estimated=True,
                    ok=False,
                    error=err_detail,
                )
                break
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                res = LLMResponse(
                    content="",
                    model=target_model,
                    prompt_tokens=est_prompt,
                    completion_tokens=0,
                    total_tokens=est_prompt,
                    latency_ms=latency_ms,
                    usage_estimated=True,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
                break

        assert res is not None
        _log_llm_call(self.logger, res, cfg, redact_terms)
        return res


class MockLLMClient(LLMClient):
    """Deterministic mock LLM client for zero-cost offline unit and integration tests."""

    def __init__(
        self,
        responses: list[str] | None = None,
        handler: Callable[[list[dict[str, str]], str, GenerationConfig], str] | None = None,
        default_model: str = "mock-llm",
        logger: JsonlLogger | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.default_model = default_model
        self.logger = logger
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        gen_config: GenerationConfig | None = None,
        redact_terms: list[str] | None = None,
        response_reserve_tokens: int = 400,
    ) -> LLMResponse:
        target_model = model or self.default_model
        cfg = _cap_generation_config(gen_config, response_reserve_tokens)
        started = time.perf_counter()
        self.calls.append({"messages": messages, "model": target_model, "gen_config": cfg})

        if self._handler is not None:
            content = self._handler(messages, target_model, cfg)
        elif self._responses:
            content = self._responses.pop(0)
        else:
            content = json.dumps(
                {
                    "thought": "No scripted response left; requesting clarification.",
                    "intent": "clarify",
                    "action": None,
                    "args": {},
                    "missing_fields": [],
                    "secondary_requests": [],
                    "needs_confirmation": False,
                    "reply": "Could you please clarify your Office Facilities Desk request?",
                }
            )

        latency_ms = max(0.1, (time.perf_counter() - started) * 1000.0)
        prompt_tokens = estimate_messages_tokens(messages)
        completion_tokens = estimate_tokens(content)
        res = LLMResponse(
            content=content,
            model=target_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            usage_estimated=True,
            ok=True,
        )
        _log_llm_call(self.logger, res, cfg, redact_terms)
        return res


_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_TIME_RANGE_RE = re.compile(r"\b([01]\d|2[0-3]):([0-5]\d)\s*(?:-|to)\s*([01]\d|2[0-3]):([0-5]\d)\b")
_ROOM_RE = re.compile(r"\b(R\d{3})\b", re.IGNORECASE)
_BOOKING_ID_RE = re.compile(r"\b(BK-[A-Z0-9]+)\b", re.IGNORECASE)


def demo_facilities_mock_handler(
    messages: list[dict[str, str]],
    model: str,
    cfg: GenerationConfig,
) -> str:
    """Deterministic offline handler for interactive --mock CLI demos."""
    del model, cfg
    user_text = ""
    obs_text = ""
    for msg in messages:
        if msg.get("role") == "user":
            user_text = msg.get("content", "")
        elif msg.get("role") == "system" and msg.get("content", "").startswith("Tool observations:"):
            obs_text = msg.get("content", "")

    lower = user_text.lower()
    if obs_text:
        return json.dumps({
            "thought": "Summarizing verified tool observation for the customer.",
            "intent": "final_answer",
            "action": None,
            "args": {},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": obs_text.replace("Tool observations:\n", ""),
        })

    if any(word in lower for word in ("pizza", "flight", "weather", "movie", "cricket")):
        return json.dumps({
            "thought": "Out of scope for Office Facilities Desk.",
            "intent": "out_of_scope",
            "action": None,
            "args": {},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "I can only help with Office Facilities Desk tasks (rooms, bookings, and maintenance tickets).",
        })

    if "my request" in lower or "my booking" in lower or "my ticket" in lower:
        return json.dumps({
            "thought": "Listing customer requests.",
            "intent": "facility_action",
            "action": "list_my_requests",
            "args": {},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "Listing your bookings and maintenance tickets.",
        })

    date_m = _DATE_RE.search(user_text)
    time_m = _TIME_RANGE_RE.search(user_text)
    room_m = _ROOM_RE.search(user_text)
    bk_m = _BOOKING_ID_RE.search(user_text)

    if "cancel" in lower and bk_m:
        return json.dumps({
            "thought": "Cancelling booking after confirmation.",
            "intent": "facility_action",
            "action": "cancel_booking",
            "args": {"booking_id": bk_m.group(1).upper()},
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": True,
            "reply": f"Please confirm cancelling booking {bk_m.group(1).upper()}.",
        })

    if "ticket" in lower or "ac " in lower or "light" in lower or "leak" in lower or "broken" in lower:
        cat = "hvac" if ("ac" in lower or "cooling" in lower) else "general"
        return json.dumps({
            "thought": "Raising maintenance ticket with confirmation.",
            "intent": "facility_action",
            "action": "raise_maintenance_ticket",
            "args": {
                "location": "Office Floor",
                "category": cat,
                "description": user_text[:200],
                "priority": "medium",
            },
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": True,
            "reply": "Please confirm raising this maintenance ticket.",
        })

    if "book" in lower:
        if date_m and time_m and room_m:
            return json.dumps({
                "thought": "All booking fields present; requesting confirmation.",
                "intent": "facility_action",
                "action": "book_room",
                "args": {
                    "room_id": room_m.group(1).upper(),
                    "booking_date": date_m.group(1),
                    "start_time": f"{time_m.group(1)}:{time_m.group(2)}",
                    "end_time": f"{time_m.group(3)}:{time_m.group(4)}",
                    "purpose": "Team meeting",
                    "attendees": 2,
                },
                "missing_fields": [],
                "secondary_requests": [],
                "needs_confirmation": True,
                "reply": f"Please confirm booking {room_m.group(1).upper()}.",
            })
        missing = [
            name for name, ok in (
                ("room_id", room_m is not None),
                ("booking_date", date_m is not None),
                ("start_time/end_time", time_m is not None),
            ) if not ok
        ]
        return json.dumps({
            "thought": "Missing booking details.",
            "intent": "clarify",
            "action": None,
            "args": {},
            "missing_fields": missing,
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": f"Please specify the missing details to book: {', '.join(missing)}.",
        })

    if ("available" in lower or "check" in lower or "room" in lower) and date_m and time_m:
        return json.dumps({
            "thought": "Checking room availability.",
            "intent": "facility_action",
            "action": "check_room_availability",
            "args": {
                "booking_date": date_m.group(1),
                "start_time": f"{time_m.group(1)}:{time_m.group(2)}",
                "end_time": f"{time_m.group(3)}:{time_m.group(4)}",
                "min_capacity": 1,
            },
            "missing_fields": [],
            "secondary_requests": [],
            "needs_confirmation": False,
            "reply": "Checking room availability.",
        })

    return json.dumps({
        "thought": "Asking for specific facilities request.",
        "intent": "clarify",
        "action": None,
        "args": {},
        "missing_fields": ["request_details"],
        "secondary_requests": [],
        "needs_confirmation": False,
        "reply": "Please specify a room check/booking (e.g. R201 YYYY-MM-DD HH:MM-HH:MM), ticket, or 'my requests'.",
    })


def create_llm_client(
    settings: Settings,
    logger: JsonlLogger | None = None,
    use_mock: bool = False,
) -> LLMClient:
    """Create either the live OpenAI-compatible client or offline demo MockLLMClient."""
    if use_mock or not settings.llm_api_key:
        return MockLLMClient(
            handler=demo_facilities_mock_handler,
            default_model="mock-demo",
            logger=logger,
        )
    return OpenAICompatibleClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        default_model=settings.llm_model_primary,
        timeout_seconds=settings.llm_timeout_seconds,
        logger=logger,
        default_reasoning_effort=settings.llm_reasoning_effort or None,
    )
