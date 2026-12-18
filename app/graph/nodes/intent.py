"""intent_recognition：结构化意图识别（闭集枚举）+ 代码校验 + 槽位合并。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.infra.brain import classify_intent
from app.infra.obs import log_event
from app.infra.settings import get_settings
from app.infra.store import get_store


def intent_node(state: ShopState) -> dict:
    settings = get_settings()
    store = get_store()
    text = state.get("sanitized_input") or ""
    history = list(state.get("messages") or [])[:-1][-6:]
    pending = {
        "active_flow": state.get("active_flow"),
        "intent": state.get("intent"),
        "slots": state.get("slots"),
        "active_task": state.get("active_task"),
    }
    result = classify_intent(text, history, pending, store.list_products())
    intent = result["intent"]
    slots = dict(result["slots"] or {})
    updates: dict = {
        "intent": intent,
        "tokens_used": int(state.get("tokens_used") or 0) + int(result.get("tokens_in", 0))
        + int(result.get("tokens_out", 0)),
        "stage": "after_intent",
        "last_node": "intent_recognition",
    }

    confidence = float(intent.get("confidence", 0.0))
    primary = intent.get("primary", "unknown")
    is_clear = primary != "unknown" and confidence >= settings.intent_confidence_threshold

    if result.get("is_continuation"):
        # 多轮续答：保留队列/澄清计数，槽位已由 classify_intent 合并
        updates["slots"] = slots
        log_event("intent", intent=primary, confidence=confidence, continuation=True)
        return updates

    if is_clear:
        updates.update({
            "task_queue": [],
            "active_task": None,
            "as_prep_rounds": {},
            "clarification_count": 0,
            "active_flow": None,
        })
    else:
        updates.update({"task_queue": [], "active_task": None, "as_prep_rounds": {}, "active_flow": None})
        if (state.get("active_flow") != "awaiting_clarify") and int(state.get("clarification_count") or 0) == 0:
            updates["clarification_count"] = 0

    subs = intent.get("sub_intents") or []
    needs_reason = primary in {"aftersale_return_refund", "aftersale_price_match"} or any(
        s in {"aftersale_return_refund", "aftersale_price_match"} for s in subs
    )
    if needs_reason and not slots.get("reason"):
        slots["reason"] = text[:200]
    updates["slots"] = slots
    log_event("intent", intent=primary, confidence=confidence, sub_intents=subs,
              injection_flags=state.get("injection_flags") or [])
    return updates
