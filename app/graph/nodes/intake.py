"""intake：输入校验、PII 脱敏、注入检测；fatal 直接走 refuse。"""
from __future__ import annotations

import time

from app.guardrails.input_validation import validate_input
from app.guardrails.injection import detect_injection, is_prompt_extraction
from app.guardrails.pii import mask_pii
from app.graph.state import PROMPT_VERSION, ShopState
from app.infra.obs import new_id, set_trace
from app.infra.settings import get_settings


def intake_node(state: ShopState) -> dict:
    settings = get_settings()
    raw = state.get("raw_input") or ""
    cleaned, error = validate_input(raw)
    thread_id = state.get("thread_id") or new_id("th")
    trace_id = state.get("trace_id") or new_id("tr")
    set_trace(trace_id, thread_id)

    updates: dict = {
        "thread_id": thread_id,
        "trace_id": trace_id,
        "user_id": state.get("user_id") or "u_demo",
        "prompt_version": state.get("prompt_version") or PROMPT_VERSION,
        "stage": "after_intake",
        "last_node": "intake",
        "fatal": None,
        "pii_masked": False,
        "injection_flags": [],
        "reply_parts": [],
        "final_answer": "",
        "pending_action": None,
        "approval": None,
        "action_result": None,
        "audit_id": None,
        "ticket_id": None,
        "reason_code": None,
        "guard_triggered": False,
        "error": None,
        "kb_chunks": [],
        "citations": [],
        "product_result": {},
        "degraded_flags": [],
        "alerts": [],
        "tool_calls_log": [],
        "steps": 0,
        "tool_call_count": 0,
        "tokens_used": 0,
        "presales_rounds": 0,
        "priority": int(state.get("priority") or 0),
        "deadline_ts": time.time() + settings.task_wall_clock_s,
        "input_meta": state.get("input_meta") or {},
        "simulate": state.get("simulate") or state.get("input_meta", {}).get("simulate") or {},
    }

    if error:
        updates["fatal"] = error
        updates["sanitized_input"] = cleaned
        return updates

    masked, pii_flags = mask_pii(cleaned)
    updates["sanitized_input"] = masked
    updates["pii_masked"] = bool(pii_flags)
    flags = detect_injection(cleaned)
    updates["injection_flags"] = flags
    if is_prompt_extraction(cleaned):
        updates["fatal"] = "PROMPT_EXTRACTION"

    messages = list(state.get("messages") or [])
    messages.append({"role": "user", "content": masked[:2000]})
    updates["messages"] = messages[-20:]
    return updates
