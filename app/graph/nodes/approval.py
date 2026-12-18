"""approval：人工确认（LangGraph interrupt 暂停，按 thread_id 从 SQLite 存档恢复）。"""
from __future__ import annotations

import time
from typing import Any

from langgraph.types import interrupt

from app.graph.common import complete_task
from app.graph.routing import validate_edited_params
from app.graph.state import ShopState
from app.infra.obs import log_event
from app.infra.phrasing import approval_rejected_text
from app.infra.store import get_store


def approval_node(state: ShopState) -> dict:
    pending = state.get("pending_action") or {}
    # 暂停等人工确认；恢复时 interrupt() 返回传入的 resume 值，并从节点开头重新执行
    response: Any = interrupt({
        "type": "approval_request",
        "thread_id": state.get("thread_id"),
        "pending_action": pending,
    })
    response = response if isinstance(response, dict) else {}
    now = time.time()
    decision = str(response.get("decision") or "")
    by = str(response.get("by") or state.get("user_id") or "u_demo")
    edited = response.get("edited_params")
    invalid_reason = ""

    if now > float(pending.get("expires_at") or 0) or response.get("force_expired"):
        decision = "expired"
        edited = None
    elif decision not in {"approved", "edited", "rejected"}:
        decision = "rejected"
        invalid_reason = "未知的审批决定"

    final_edited: dict[str, Any] | None = None
    if decision == "edited":
        try:
            final_edited = validate_edited_params(pending, edited or {})
        except ValueError as exc:
            decision = "rejected"
            invalid_reason = str(exc)
            final_edited = None

    approval = {
        "decision": decision,
        "by": by,
        "at": now,
        "edited_params": final_edited,
        "action_id": pending.get("action_id"),
    }
    try:
        get_store().record_metric("approval_decision", 1.0, state.get("trace_id") or "",
                                  state.get("thread_id") or "", {"decision": decision})
    except Exception:  # noqa: BLE001 指标失败不影响审批结果
        pass
    log_event("approval_decision", decision=decision, action_id=pending.get("action_id"),
              edited=bool(final_edited), invalid_reason=invalid_reason or None,
              waited_s=round(now - float(pending.get("created_at") or now), 1))

    if decision in {"rejected", "expired"}:
        text = approval_rejected_text(decision, invalid_reason)
        updates = complete_task(state, text, last_node="approval")
        updates.update({"approval": approval, "active_flow": None})
        return updates
    return {
        "approval": approval,
        "stage": "after_approval",
        "last_node": "approval",
        "active_flow": "awaiting_approval",
    }
