"""Small-context window enforcer (3,000 total = 2,600 input + 400 reply reserve)."""

from __future__ import annotations

from dataclasses import dataclass, field

from servicemate.llm_client import estimate_messages_tokens, estimate_tokens
from servicemate.logger import JsonlLogger

TRIM_STRATEGIES = ("priority_trim", "drop_memory_first")


@dataclass(frozen=True)
class BudgetResult:
    """Assembled messages guaranteed to fit inside max_input_tokens with trimming audit."""

    messages: list[dict[str, str]]
    total_input_tokens: int
    max_input_tokens: int
    response_reserve_tokens: int
    max_context_tokens: int
    breakdown: dict[str, int]
    trimmed: bool
    trim_decisions: list[str] = field(default_factory=list)
    strategy: str = "priority_trim"


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    suffix = "...[truncated]"
    max_chars = max(0, max_tokens * 4 - len(suffix))
    if max_chars <= 0:
        return suffix[: max_tokens * 4]
    return text[:max_chars].rstrip() + suffix


def _assemble_messages(
    system_prompt: str,
    state_summary: str,
    memories: list[str],
    history_messages: list[dict[str, str]],
    tool_observations: list[str],
    user_message: str,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    breakdown = {
        "system": estimate_tokens(system_prompt) + 4,
        "state": 0,
        "memory": 0,
        "history": 0,
        "observations": 0,
        "user": 0,
        "framing": 2,
    }

    if state_summary:
        content = f"Active state: {state_summary}"
        messages.append({"role": "system", "content": content})
        breakdown["state"] = estimate_tokens(content) + 4

    if memories:
        mem_block = "Customer memory:\n" + "\n".join(f"- {m}" for m in memories)
        messages.append({"role": "system", "content": mem_block})
        breakdown["memory"] = estimate_tokens(mem_block) + 4

    for msg in history_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        messages.append({"role": role, "content": content})
        breakdown["history"] += estimate_tokens(role) + estimate_tokens(content) + 4

    if tool_observations:
        obs_block = "Tool observations:\n" + "\n".join(f"- {obs}" for obs in tool_observations)
        messages.append({"role": "system", "content": obs_block})
        breakdown["observations"] = estimate_tokens(obs_block) + 4

    messages.append({"role": "user", "content": user_message})
    breakdown["user"] = estimate_tokens("user") + estimate_tokens(user_message) + 4
    return messages, breakdown


def enforce_context_budget(
    system_prompt: str,
    user_message: str,
    state_summary: str = "",
    memories: list[str] | None = None,
    history_messages: list[dict[str, str]] | None = None,
    tool_observations: list[str] | None = None,
    max_context_tokens: int = 3000,
    response_reserve_tokens: int = 400,
    strategy: str = "priority_trim",
    logger: JsonlLogger | None = None,
    customer_id: str | None = None,
) -> BudgetResult:
    """Enforce V01 input token budget (<= 2,600) and record every trimming decision."""
    if strategy not in TRIM_STRATEGIES:
        raise ValueError(f"Unsupported trimming strategy '{strategy}'.")
    max_input_tokens = max_context_tokens - response_reserve_tokens
    if max_input_tokens <= 0:
        raise ValueError("max_context_tokens must exceed response_reserve_tokens.")

    cur_system = system_prompt
    cur_state = state_summary.strip()
    cur_memories = list(memories or [])
    cur_history = [dict(m) for m in (history_messages or [])]
    cur_obs = list(tool_observations or [])
    cur_user = user_message
    decisions: list[str] = []

    def _current_tokens() -> tuple[list[dict[str, str]], dict[str, int], int]:
        msgs, brk = _assemble_messages(
            cur_system, cur_state, cur_memories, cur_history, cur_obs, cur_user
        )
        return msgs, brk, estimate_messages_tokens(msgs)

    def _drop_history_oldest() -> bool:
        if not cur_history:
            return False
        dropped = cur_history.pop(0)
        decisions.append(
            f"Cut oldest history turn (role={dropped.get('role', 'user')}, ~{estimate_tokens(dropped.get('content', ''))} tokens)"
        )
        return True

    def _drop_memory_tail() -> bool:
        if not cur_memories:
            return False
        idx = len(cur_memories)
        dropped = cur_memories.pop()
        decisions.append(f"Cut lowest-ranked memory #{idx} (~{estimate_tokens(dropped)} tokens)")
        return True

    def _drop_or_trim_observation() -> bool:
        if not cur_obs:
            return False
        if len(cur_obs) > 1:
            dropped = cur_obs.pop(0)
            decisions.append(f"Cut oldest tool observation (~{estimate_tokens(dropped)} tokens)")
            return True
        # Single oversized observation: shrink proportionally toward remaining budget
        _, _, total_now = _current_tokens()
        excess = total_now - max_input_tokens
        obs_tokens = estimate_tokens(cur_obs[0])
        target_obs_tokens = max(20, obs_tokens - excess - 12)
        if target_obs_tokens < obs_tokens:
            cur_obs[0] = _truncate_text_to_tokens(cur_obs[0], target_obs_tokens)
            decisions.append(
                f"Truncated tool observation from ~{obs_tokens} to ~{estimate_tokens(cur_obs[0])} tokens"
            )
            return True
        dropped = cur_obs.pop(0)
        decisions.append(f"Cut remaining tool observation (~{estimate_tokens(dropped)} tokens)")
        return True

    def _drop_state() -> bool:
        nonlocal cur_state
        if not cur_state:
            return False
        toks = estimate_tokens(cur_state)
        cur_state = ""
        decisions.append(f"Cut active state summary (~{toks} tokens)")
        return True

    trim_order = (
        (_drop_history_oldest, _drop_memory_tail, _drop_or_trim_observation, _drop_state)
        if strategy == "priority_trim"
        else (_drop_memory_tail, _drop_state, _drop_history_oldest, _drop_or_trim_observation)
    )

    msgs, brk, total = _current_tokens()
    while total > max_input_tokens:
        progressed = False
        for action_fn in trim_order:
            if action_fn():
                progressed = True
                break
        if not progressed:
            break
        msgs, brk, total = _current_tokens()

    # Extreme edge case: even system + user alone exceeds max_input_tokens
    if total > max_input_tokens and cur_user:
        user_tokens = estimate_tokens(cur_user)
        excess = total - max_input_tokens
        target_user = max(10, user_tokens - excess - 6)
        cur_user = _truncate_text_to_tokens(cur_user, target_user)
        decisions.append(
            f"Truncated oversized user message from ~{user_tokens} to ~{estimate_tokens(cur_user)} tokens"
        )
        msgs, brk, total = _current_tokens()

    if total > max_input_tokens and cur_system:
        sys_tokens = estimate_tokens(cur_system)
        excess = total - max_input_tokens
        target_sys = max(20, sys_tokens - excess - 6)
        cur_system = _truncate_text_to_tokens(cur_system, target_sys)
        decisions.append(
            f"Truncated system prompt from ~{sys_tokens} to ~{estimate_tokens(cur_system)} tokens"
        )
        msgs, brk, total = _current_tokens()

    result = BudgetResult(
        messages=msgs,
        total_input_tokens=total,
        max_input_tokens=max_input_tokens,
        response_reserve_tokens=response_reserve_tokens,
        max_context_tokens=max_context_tokens,
        breakdown=brk,
        trimmed=len(decisions) > 0,
        trim_decisions=decisions,
        strategy=strategy,
    )

    if logger is not None:
        logger.log_event(
            "context_budget",
            {
                "customer_id": customer_id,
                "strategy": strategy,
                "total_input_tokens": result.total_input_tokens,
                "max_input_tokens": result.max_input_tokens,
                "response_reserve_tokens": result.response_reserve_tokens,
                "max_context_tokens": result.max_context_tokens,
                "breakdown": result.breakdown,
                "trimmed": result.trimmed,
                "trim_decisions": result.trim_decisions,
            },
        )
    return result
