"""clarify：低置信/打平时由大模型自然澄清 1 次；仍不懂由 dispatch 转 handoff。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.infra.brain import compose_clarify_reply


def clarify_node(state: ShopState) -> dict:
    intent = state.get("intent") or {}
    candidates = state.get("clarification_candidates") or intent.get("candidates") or []
    history = list(state.get("messages") or [])[:-1][-6:]
    gen = compose_clarify_reply(state.get("sanitized_input") or "", history, candidates)
    count = int(state.get("clarification_count") or 0) + 1
    return {
        "clarification_count": count,
        "clarification_candidates": candidates,
        "reply_parts": list(state.get("reply_parts") or []) + [gen["reply"]],
        "tokens_used": int(state.get("tokens_used") or 0) + int(gen["tokens_in"]) + int(gen["tokens_out"]),
        "active_flow": "awaiting_clarify",
        "stage": "after_clarify",
        "last_node": "clarify",
    }
