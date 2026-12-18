"""respond：组装最终回复、输出扫描、写会话记录、打点。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.guardrails.injection import scan_output
from app.infra.obs import log_event
from app.infra.settings import get_settings
from app.infra.store import get_store

_PROMPT_MARKERS = [
    "你是小店客服系统的意图识别器",
    "只根据提供的资料片段回答，不允许编造",
    "只根据提供的「商品事实」和「选购资料」作答",
]


def respond_node(state: ShopState) -> dict:
    settings = get_settings()
    store = get_store()
    parts = [p for p in (state.get("reply_parts") or []) if p]
    if not parts:
        if state.get("pending_action") and state.get("approval"):
            parts = ["已收到您的确认。"]
        else:
            parts = ["好的。"]
    final = "\n\n".join(parts)

    leaks = scan_output(final, _PROMPT_MARKERS)
    if leaks:
        log_event("output_scan_blocked", level="error", hits=leaks, thread_id=state.get("thread_id"))
        final = "抱歉，这条回复包含不适合展示的内容，已为您转人工处理。"

    thread_id = state.get("thread_id") or "th-default"
    trace_id = state.get("trace_id") or ""
    try:
        store.add_conversation(thread_id, trace_id, "assistant", final)
    except Exception as exc:  # noqa: BLE001 会话记录失败不影响回复
        log_event("conversation_write_failed", level="warning", error_type=type(exc).__name__)

    messages = list(state.get("messages") or [])[-20:]
    messages.append({"role": "assistant", "content": final})

    tokens = int(state.get("tokens_used") or 0)
    unit = (settings.input_price_per_1k + settings.output_price_per_1k) / 2.0
    cost = round(tokens / 1000.0 * unit, 6)
    intent_primary = (state.get("intent") or {}).get("primary") or "unknown"
    try:
        store.record_metric("task_finished", 1.0, trace_id, thread_id, {
            "intent": intent_primary, "tokens": tokens, "cost": cost,
            "reason_code": state.get("reason_code") or "", "ticket_id": state.get("ticket_id") or "",
            "degraded": bool(state.get("degraded_flags")),
        })
        store.record_metric("tokens_used", float(tokens), trace_id, thread_id)
        store.record_metric("cost", cost, trace_id, thread_id)
        for flag in state.get("degraded_flags") or []:
            store.record_metric("degraded", 1.0, trace_id, thread_id, {"flag": flag})
    except Exception:  # noqa: BLE001 指标失败不影响回复
        pass
    log_event("respond", intent=intent_primary, tokens=tokens, cost=cost,
              degraded_flags=state.get("degraded_flags") or [], ticket_id=state.get("ticket_id"),
              audit_id=state.get("audit_id"))
    return {
        "final_answer": final,
        "messages": messages,
        "stage": "done",
        "last_node": "respond",
    }
