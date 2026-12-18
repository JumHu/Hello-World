"""refund_prepare：算钱 + 生成待确认申请单。金额只来自 calc_refund 工具返回值，模型不算数。"""
from __future__ import annotations

import time

from app.graph.common import complete_task, guard_fail, make_ctx, mark_exception
from app.graph.routing import GuardError, current_intent, is_valid_verification
from app.graph.state import ShopState
from app.infra.obs import log_event
from app.infra.phrasing import refund_not_eligible_text
from app.infra.settings import get_settings
from app.infra.store import get_store
from app.tools.registry import execute_tool


def refund_prepare_node(state: ShopState) -> dict:
    settings = get_settings()
    store = get_store()
    intent = current_intent(state)
    slots = state.get("slots") or {}
    order_id = str(slots.get("order_id") or "").upper()
    try:
        if not is_valid_verification(state, order_id):
            raise GuardError("verification", "订单不在已核验集合或核验已过期/未通过")
    except GuardError as exc:
        return {**guard_fail(state, exc.check, exc.message), "last_node": "refund_prepare"}

    reason = str(slots.get("reason") or "")
    if intent == "aftersale_price_match":
        action_type = "price_match"
    elif any(k in reason for k in ("换货", "换一个", "换个", "换新")):
        action_type = "reship"
    else:
        action_type = "refund"

    ctx = make_ctx(state, "aftersales")
    res = execute_tool("calc_refund", {"order_id": order_id, "action_type": action_type, "reason": reason}, ctx)
    logs = list(state.get("tool_calls_log") or []) + ctx.tool_calls_log
    if not res["ok"]:
        code = "TOOL_UNAVAILABLE" if res["error_code"] == "TOOL_UNAVAILABLE" else "RULE_UNDECIDED"
        return {**mark_exception(state, code, detail=f"calc_refund failed: {res.get('error')}"),
                "tool_calls_log": logs, "last_node": "refund_prepare"}
    calc = res["data"]
    if calc.get("undecided"):
        return {**mark_exception(state, "RULE_UNDECIDED", detail=str(calc.get("rule_title") or "undecided")),
                "tool_calls_log": logs, "evidence": [calc], "last_node": "refund_prepare"}
    if not calc.get("eligible"):
        updates = complete_task(state, refund_not_eligible_text(calc), last_node="refund_prepare")
        updates.update({"tool_calls_log": logs, "pending_action": None, "active_flow": None})
        return updates

    now = time.time()
    action_id = store.next_id("action", "ACT", 6)
    pending = {
        "action_id": action_id,
        "type": action_type,
        "order_id": order_id,
        "amount": float(calc["amount"]),  # 原样来自 calc_refund
        "product_name": calc.get("product_name", ""),
        "qty": calc.get("qty", 1),
        "reason": reason or str(calc.get("rule_title") or ""),
        "rule_title": calc.get("rule_title", ""),
        "rule_cite": calc.get("rule_cite", ""),
        "rule_excerpt": calc.get("rule_excerpt", ""),
        "freight_payer": calc.get("freight_payer", ""),
        "evidence": {"calc": calc},
        "created_at": now,
        "expires_at": now + settings.approval_ttl_s,
        "requested_by": state.get("user_id") or "u_demo",
    }
    log_event("pending_action_created", action_id=action_id, action_type=action_type, order_id=order_id,
              amount=pending["amount"], rule_cite=pending["rule_cite"])
    store.record_metric("pending_action", 1.0, state.get("trace_id") or "", state.get("thread_id") or "",
                        {"type": action_type})
    return {
        "pending_action": pending,
        "tool_calls_log": logs,
        "active_flow": "awaiting_approval",
        "stage": "after_prepare",
        "last_node": "refund_prepare",
    }
