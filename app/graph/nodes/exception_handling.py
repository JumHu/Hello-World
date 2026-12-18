"""exception_handling / handoff：统一收口，按原因码建工单并给出话术。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.infra.obs import log_event
from app.infra.phrasing import HANDOFF_TEMPLATES
from app.infra.store import get_store


def build_ticket_summary(state: ShopState, code: str) -> str:
    intent = state.get("intent") or {}
    verification = state.get("verification") or {}
    detail = (state.get("error") or {}).get("detail") or ""
    text = (state.get("sanitized_input") or "")[:160]
    return (
        f"原因码={code}；意图={intent.get('primary')}；子意图={intent.get('sub_intents')}；"
        f"槽位={state.get('slots')}；核验状态={verification.get('status')}；"
        f"核验尝试次数={verification.get('attempts')}；已执行动作数={len(state.get('tool_calls_log') or [])}；"
        f"用户最新消息={text!r}；详情={detail}"
    )


def create_ticket_and_reply(state: ShopState, code: str, priority: int = 0) -> tuple[str | None, str]:
    store = get_store()
    summary = build_ticket_summary(state, code)
    ticket_id: str | None = None
    try:
        ticket_id = store.create_ticket(
            thread_id=state.get("thread_id") or "th-default",
            user_id=state.get("user_id") or "u_demo",
            summary=summary,
            intent=state.get("intent"),
            slots=state.get("slots") or {},
            verification=state.get("verification") or {},
            actions_taken=state.get("tool_calls_log") or [],
            evidence=[{"citations": state.get("citations") or []},
                      {"pending_action": state.get("pending_action")},
                      {"kb_chunks": [c.get("chunk_id") for c in (state.get("kb_chunks") or [])]}],
            reason_code=code,
            priority=priority,
        )
        template = HANDOFF_TEMPLATES.get(code, HANDOFF_TEMPLATES["INTENT_UNCLEAR"])
        reply = template.format(ticket_id=ticket_id)
    except Exception as exc:  # noqa: BLE001 写库失败 → 退化为只回复"已转人工" + error 日志
        log_event("ticket_write_failed", level="error", error_type=type(exc).__name__, reason_code=code)
        reply = "已为您转人工客服继续处理，工单号暂时生成失败，客服会尽快联系您。"
    try:
        store.record_metric("handoff", 1.0, state.get("trace_id") or "", state.get("thread_id") or "",
                            {"reason_code": code, "priority": priority})
    except Exception:  # noqa: BLE001 指标失败不影响业务
        pass
    return ticket_id, reply


def exception_handling_node(state: ShopState) -> dict:
    code = state.get("reason_code") or "INTENT_UNCLEAR"
    priority = int(state.get("priority") or 0)
    ticket_id, reply = create_ticket_and_reply(state, code, priority)
    if state.get("guard_triggered"):
        log_event("alert_guard_blocked", level="error", reason_code=code,
                  detail=(state.get("error") or {}).get("detail"), thread_id=state.get("thread_id"))
        try:
            get_store().record_metric("guard_blocked", 1.0, state.get("trace_id") or "",
                                      state.get("thread_id") or "", {"reason_code": code})
        except Exception:  # noqa: BLE001
            pass
    return {
        "stage": "after_exception",
        "last_node": "exception_handling",
        "ticket_id": ticket_id,
        "reply_parts": list(state.get("reply_parts") or []) + [reply],
        "active_flow": None,
        "task_queue": [],
        "pending_action": None,
    }


def handoff_node(state: ShopState) -> dict:
    code = state.get("reason_code") or "USER_REQUESTED_HUMAN"
    priority = max(int(state.get("priority") or 0), 1 if code == "COMPLAINT" else 0)
    ticket_id, reply = create_ticket_and_reply(state, code, priority)
    return {
        "stage": "after_exception",
        "last_node": "handoff",
        "ticket_id": ticket_id,
        "reply_parts": list(state.get("reply_parts") or []) + [reply],
        "active_flow": None,
        "task_queue": [],
        "pending_action": None,
    }
