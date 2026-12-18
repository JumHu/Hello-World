"""路由表、核验/审批守卫（纯代码，全部可单测）。这里是"方向"的唯一来源。"""
from __future__ import annotations

import time
from typing import Any

from app.infra.settings import get_settings

PRESALE_INTENTS = [
    "presale_recommend", "presale_consult", "presale_stock_promo", "presale_add_to_cart",
]
AFTERSALE_INTENTS = [
    "aftersale_logistics", "aftersale_return_refund", "aftersale_price_match", "aftersale_policy_qa",
]
OTHER_INTENTS = ["out_of_scope", "human_request", "complaint", "unknown"]
PRIMARY_INTENTS = PRESALE_INTENTS + AFTERSALE_INTENTS + ["mixed"] + OTHER_INTENTS
SUBTASK_INTENTS = PRESALE_INTENTS + AFTERSALE_INTENTS

INTENT_LABELS = {
    "presale_recommend": "售前·推荐",
    "presale_consult": "售前·商品咨询",
    "presale_stock_promo": "售前·库存优惠",
    "presale_add_to_cart": "售前·加购物车",
    "aftersale_logistics": "售后·查订单物流",
    "aftersale_return_refund": "售后·退换退款",
    "aftersale_price_match": "售后·价保补差",
    "aftersale_policy_qa": "售后·规则咨询",
    "mixed": "混合诉求",
    "out_of_scope": "超出范围（下单/付款/改地址/改价）",
    "human_request": "转人工",
    "complaint": "投诉",
    "unknown": "看不懂",
}

NEEDS_VERIFY = {"aftersale_logistics", "aftersale_return_refund", "aftersale_price_match"}
NEEDS_APPROVAL = {"aftersale_return_refund", "aftersale_price_match"}
AFTERSALE_MONEY_INTENTS = {"aftersale_return_refund", "aftersale_price_match"}
ALLOWED_ACTION_TYPES = {"refund", "reship", "price_match"}

SLOT_LABELS = {
    "order_id": "订单号",
    "phone_last4": "下单手机尾号后四位",
    "sku": "商品名称或型号",
    "quantity": "数量",
    "reason": "退换原因",
    "budget": "预算",
    "use_case": "使用场景",
}


class GuardError(Exception):
    """非法状态转移 / 守卫拦截。统一落异常处理并告警。"""

    def __init__(self, check: str, message: str, code: str = "GUARD_BLOCKED") -> None:
        super().__init__(message)
        self.check = check
        self.message = message
        self.code = code


def required_slots(intent: str, slots: dict[str, Any]) -> list[str]:
    """只对会产生确定性动作或核验/资金操作拦截缺参；售前咨询/推荐/库存优惠缺信息由大模型自然回应。"""
    slots = slots or {}
    if intent == "presale_add_to_cart":
        need = ["sku", "quantity"]
    elif intent == "aftersale_logistics":
        need = ["order_id", "phone_last4"]
    elif intent == "aftersale_return_refund":
        need = ["order_id", "phone_last4", "reason"]
    elif intent == "aftersale_price_match":
        need = ["order_id", "phone_last4"]
    else:
        need = []
    missing = []
    for slot in need:
        value = slots.get(slot)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(slot)
    return missing


def is_valid_verification(state: dict[str, Any], order_id: str | None, now: float | None = None) -> bool:
    if not order_id:
        return False
    verification = state.get("verification") or {}
    if verification.get("status") != "passed":
        return False
    if order_id.upper() not in [str(x).upper() for x in (verification.get("verified_order_ids") or [])]:
        return False
    expires_at = verification.get("expires_at") or 0
    return float(expires_at) > (now if now is not None else time.time())


def validate_edited_params(original: dict[str, Any], edited: dict[str, Any]) -> dict[str, Any]:
    """改参重过 schema 与风险校验：只允许改 amount（只能改小）与 reason。"""
    if not isinstance(edited, dict):
        raise ValueError("修改参数格式不正确")
    allowed = {"amount", "reason"}
    extra = set(edited.keys()) - allowed
    if extra:
        raise ValueError(f"不允许修改的字段：{', '.join(sorted(extra))}")
    out: dict[str, Any] = {}
    if "amount" in edited:
        try:
            amount = float(edited["amount"])
        except (TypeError, ValueError):
            raise ValueError("金额必须是数字")
        if amount < 0:
            raise ValueError("金额不能为负数")
        if amount > float(original["amount"]) + 1e-9:
            raise ValueError("金额只能改小不能改大，改大需退回重新审批")
        out["amount"] = round(amount, 2)
    if "reason" in edited:
        reason = str(edited["reason"])
        if len(reason) > 300:
            raise ValueError("原因说明过长")
        out["reason"] = reason
    if not out:
        raise ValueError("没有可修改的参数")
    return out


def check_execute_five(state: dict[str, Any], now: float | None = None) -> list[str]:
    """执行前五查（第 5 查幂等在节点里查）；返回未通过的检查项列表，空列表=通过。"""
    now = now if now is not None else time.time()
    failed: list[str] = []
    pending = state.get("pending_action") or {}
    approval = state.get("approval") or {}
    order_id = pending.get("order_id")
    # 1 核验通过 + 未过期 + 订单在已核验集合
    if not is_valid_verification(state, order_id, now):
        failed.append("verification")
    # 2 审批有效（approved/edited 且未过期）
    decision = approval.get("decision")
    if decision not in {"approved", "edited"}:
        failed.append("approval_decision")
    expires_at = pending.get("expires_at") or 0
    if float(expires_at) <= now:
        failed.append("approval_expired")
    # 3 改参重新校验（只能改小）
    if decision == "edited":
        try:
            validate_edited_params(pending, approval.get("edited_params") or {})
        except ValueError:
            failed.append("edited_params_invalid")
    # 4 动作类型在允许清单内
    if pending.get("type") not in ALLOWED_ACTION_TYPES:
        failed.append("action_type")
    return failed


def route_for_intent(intent: str) -> str:
    if intent in PRESALE_INTENTS:
        return "presales"
    if intent == "aftersale_policy_qa":
        return "kb_qa"
    if intent in NEEDS_VERIFY:
        return "as_prep"
    if intent == "out_of_scope":
        return "decline"
    if intent == "human_request":
        return "handoff"
    if intent == "complaint":
        return "handoff"
    if intent == "unknown":
        return "clarify"
    raise GuardError("route_for_intent", f"意图 {intent} 不在路由表内")


def current_intent(state: dict[str, Any]) -> str:
    intent = state.get("intent") or {}
    primary = intent.get("primary", "unknown")
    if primary == "mixed":
        return state.get("active_task") or ""
    return primary


def select_active_task(state: dict[str, Any]) -> dict[str, Any] | None:
    queue = state.get("task_queue") or []
    for task in queue:
        if task.get("status") == "in_progress":
            return task
    for task in queue:
        if task.get("status") == "pending":
            return task
    return None


def next_pending_task(state: dict[str, Any]) -> dict[str, Any] | None:
    for task in state.get("task_queue") or []:
        if task.get("status") == "pending":
            return task
    return None


def route_after_verify(intent: str) -> str:
    if intent == "aftersale_logistics":
        return "logistics_query"
    if intent in AFTERSALE_MONEY_INTENTS:
        return "refund_prepare"
    raise GuardError("route_after_verify", f"意图 {intent} 不需要核验后路由")


def decide(state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """dispatch 节点的唯一决策函数：读状态字段 → (下一站, 附带更新)。"""
    settings = get_settings()
    stage = state.get("stage") or "after_intake"
    if stage == "done":
        return "__end__", {}
    if stage == "after_intake":
        return ("refuse", {}) if state.get("fatal") else ("intent_recognition", {})
    if stage == "after_intent":
        intent = state.get("intent") or {}
        primary = intent.get("primary", "unknown")
        confidence = float(intent.get("confidence", 0.0))
        if primary == "mixed":
            return "task_splitter", {}
        if primary == "unknown" or confidence < settings.intent_confidence_threshold:
            if int(state.get("clarification_count") or 0) >= 1:
                return "handoff", {"reason_code": "INTENT_UNCLEAR"}
            return "clarify", {"clarification_candidates": intent.get("candidates") or []}
        if primary == "human_request":
            return "handoff", {"reason_code": "USER_REQUESTED_HUMAN"}
        if primary == "complaint":
            return "handoff", {"reason_code": "COMPLAINT", "priority": 1}
        return route_for_intent(primary), {}
    if stage in {"after_clarify", "awaiting_user"}:
        return "respond", {}
    if stage == "after_split":
        task = select_active_task(state)
        if not task:
            return "respond", {}
        updates: dict[str, Any] = {"active_task": task["intent"]}
        queue = [dict(t) for t in (state.get("task_queue") or [])]
        for t in queue:
            if t.get("intent") == task["intent"] and t.get("status") == "pending":
                t["status"] = "in_progress"
        updates["task_queue"] = queue
        return route_for_intent(task["intent"]), updates
    if stage == "after_task_done":
        pending = next_pending_task(state)
        if pending:
            queue = [dict(t) for t in (state.get("task_queue") or [])]
            for t in queue:
                if t.get("intent") == pending["intent"] and t.get("status") == "pending":
                    t["status"] = "in_progress"
            return route_for_intent(pending["intent"]), {"active_task": pending["intent"], "task_queue": queue}
        return "respond", {}
    if stage == "after_as_prep":
        if state.get("missing_slots"):
            return "respond", {}
        intent = current_intent(state)
        order_id = (state.get("slots") or {}).get("order_id")
        if is_valid_verification(state, order_id):
            return route_after_verify(intent), {}
        return "verify", {}
    if stage == "after_verify":
        verification = state.get("verification") or {}
        status = verification.get("status")
        intent = current_intent(state)
        if status == "passed":
            return route_after_verify(intent), {}
        if status in {"timeout", "error"}:
            return "exception_handling", {"reason_code": "VERIFY_TIMEOUT"}
        if status == "failed" and int(verification.get("attempts") or 0) >= 3:
            return "exception_handling", {"reason_code": "VERIFY_FAILED"}
        return "respond", {}
    if stage == "after_prepare":
        return ("approval", {}) if state.get("pending_action") else ("respond", {})
    if stage == "after_approval":
        approval = state.get("approval") or {}
        if approval.get("decision") in {"approved", "edited"}:
            return "execute", {}
        return "respond", {}
    if stage == "need_exception":
        return "exception_handling", {}
    if stage == "after_guard_error":
        return "exception_handling", {}
    if stage in {"after_exception", "after_refuse"}:
        return "respond", {}
    return "exception_handling", {"reason_code": "GUARD_BLOCKED", "guard_triggered": True}
