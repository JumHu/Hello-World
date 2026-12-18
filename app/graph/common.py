"""节点共用的小工具：任务完成、回复累积、异常收口。"""
from __future__ import annotations

from typing import Any

import time

from app.graph.routing import current_intent
from app.infra.settings import get_settings
from app.tools.registry import ToolContext


def complete_task(state: dict[str, Any], text: str, **extra: Any) -> dict[str, Any]:
    """把一条任务结果追加进 reply_parts；若是混合任务的当前子单则标记 done。"""
    updates: dict[str, Any] = {"stage": "after_task_done", "last_node": extra.pop("last_node", "")}
    parts = list(state.get("reply_parts") or [])
    if text:
        parts.append(text)
    updates["reply_parts"] = parts
    queue = [dict(t) for t in (state.get("task_queue") or [])]
    intent = current_intent(state)
    if queue:
        for task in queue:
            if task.get("intent") == intent and task.get("status") in {"pending", "in_progress"}:
                task["status"] = "done"
                task["result"] = text
                break
        updates["task_queue"] = queue
    updates.update(extra)
    return updates


def ask_user(state: dict[str, Any], question: str, active_flow: str, **extra: Any) -> dict[str, Any]:
    """需要用户补充信息时：不标记任务完成，保留现场等下一轮。"""
    updates: dict[str, Any] = {
        "stage": "awaiting_user",
        "active_flow": active_flow,
        "reply_parts": list(state.get("reply_parts") or []) + [question],
    }
    updates.update(extra)
    return updates


def mark_exception(state: dict[str, Any], reason_code: str, detail: str = "",
                   guard_triggered: bool = False) -> dict[str, Any]:
    """标记异常 → dispatch 统一送 exception_handling 建工单。"""
    alerts = list(state.get("alerts") or [])
    if guard_triggered:
        alerts.append(f"GUARD_BLOCKED: {detail}")
    return {
        "stage": "need_exception",
        "reason_code": reason_code,
        "error": {"reason_code": reason_code, "detail": detail, "guard_triggered": guard_triggered},
        "guard_triggered": guard_triggered,
        "alerts": alerts,
        "active_flow": None,
    }


def guard_fail(state: dict[str, Any], check: str, message: str) -> dict[str, Any]:
    return mark_exception(state, "GUARD_BLOCKED", detail=f"{check}: {message}", guard_triggered=True)


def budget_exceeded(state: dict[str, Any], now: float | None = None) -> bool:
    import time

    settings = get_settings()
    primary = (state.get("intent") or {}).get("primary")
    limit = settings.token_budget_mixed if primary == "mixed" else settings.token_budget
    deadline = float(state.get("deadline_ts") or 1e18)
    return (now if now is not None else time.time()) > deadline or int(state.get("tokens_used") or 0) > limit


def make_ctx(state: dict[str, Any], group: str, approval: dict[str, Any] | None = None) -> ToolContext:
    simulate = state.get("simulate") or {}
    return ToolContext(
        thread_id=state.get("thread_id") or "th-default",
        trace_id=state.get("trace_id") or "",
        allowed_group=group,
        approval=approval,
        simulate_failures=list(simulate.get("tool_failures") or []),
    )
