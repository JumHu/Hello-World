"""as_prep：售后准备，按必填槽位表检查缺什么；缺了只问缺的，问 2 轮仍缺转人工。"""
from __future__ import annotations

from app.graph.common import ask_user, mark_exception
from app.graph.routing import current_intent, required_slots
from app.graph.state import ShopState
from app.infra.phrasing import followup_question


def as_prep_node(state: ShopState) -> dict:
    intent = current_intent(state)
    slots = dict(state.get("slots") or {})
    missing = required_slots(intent, slots)
    rounds_map = dict(state.get("as_prep_rounds") or {})
    if missing:
        asked = int(rounds_map.get(intent, 0))
        if asked >= 2:
            return {**mark_exception(state, "INTENT_UNCLEAR", detail=f"missing_slots={missing} after 2 rounds"),
                    "missing_slots": missing, "last_node": "as_prep"}
        rounds_map[intent] = asked + 1
        return ask_user(state, followup_question(missing), "awaiting_slots", missing_slots=missing,
                        as_prep_rounds=rounds_map, active_task=intent, last_node="as_prep")
    return {
        "missing_slots": [],
        "active_flow": None,
        "stage": "after_as_prep",
        "last_node": "as_prep",
    }
