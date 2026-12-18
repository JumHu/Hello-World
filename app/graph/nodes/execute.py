"""execute：提交前五查 + 幂等 + 审计（只追加）。任一检查不过 → GuardError → GUARD_BLOCKED。"""
from __future__ import annotations

import hashlib
import json
import time

from app.graph.common import complete_task, guard_fail, make_ctx, mark_exception
from app.graph.routing import check_execute_five
from app.graph.state import ShopState
from app.infra.obs import log_event
from app.infra.phrasing import execution_success_text
from app.infra.store import get_store
from app.tools.registry import execute_tool


def _final_params(state: ShopState) -> dict:
    pending = state.get("pending_action") or {}
    approval = state.get("approval") or {}
    edited = approval.get("edited_params") if approval.get("decision") == "edited" else None
    amount = float((edited or {}).get("amount", pending.get("amount", 0.0)))
    reason = str((edited or {}).get("reason", pending.get("reason", "")))
    return {
        "action_id": pending.get("action_id"),
        "type": pending.get("type"),
        "order_id": pending.get("order_id"),
        "amount": round(amount, 2),
        "reason": reason,
    }


def execute_node(state: ShopState) -> dict:
    store = get_store()
    pending = state.get("pending_action") or {}
    approval = state.get("approval") or {}
    now = time.time()

    failed = check_execute_five(state, now)
    if failed:
        log_event("alert_guard_blocked", level="error", failed_checks=failed,
                  action_id=pending.get("action_id"), thread_id=state.get("thread_id"))
        return {**guard_fail(state, ",".join(failed), "提交前五查未通过"), "last_node": "execute"}

    params = _final_params(state)
    canonical = json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    idem_key = hashlib.sha256(
        f"{pending.get('action_id')}|{params['type']}|{params['order_id']}|{params['amount']}|{params['reason']}".encode("utf-8")
    ).hexdigest()
    existing = store.get_idempotency(idem_key)
    if existing:
        result = dict(existing["result"])
        audit_id = result.get("audit_id") or ""
        log_event("idempotent_hit", action_id=pending.get("action_id"), idem_key=idem_key[:12])
        store.record_metric("idempotent_hit", 1.0, state.get("trace_id") or "", state.get("thread_id") or "")
        text = execution_success_text(result, audit_id)
        updates = complete_task(state, text, last_node="execute")
        updates.update({
            "action_result": result, "audit_id": audit_id, "active_flow": None,
            "tool_call_count": int(state.get("tool_call_count") or 0),
        })
        return updates

    ctx = make_ctx(state, "aftersales", approval={**approval, "action_id": pending.get("action_id")})
    tool_name = "submit_reship" if params["type"] == "reship" else "submit_refund"
    args = {"action_id": params["action_id"], "order_id": params["order_id"], "reason": params["reason"]}
    if tool_name == "submit_refund":
        args["amount"] = params["amount"]
    res = execute_tool(tool_name, args, ctx)
    logs = list(state.get("tool_calls_log") or []) + ctx.tool_calls_log
    if not res["ok"]:
        if res["error_code"] == "PERMISSION_DENIED":
            return {**guard_fail(state, "tool_permission", "L2 工具权限校验未通过"),
                    "tool_calls_log": logs, "last_node": "execute"}
        return {**mark_exception(state, "TOOL_UNAVAILABLE", detail=f"{tool_name} submit failed: {res.get('error')}"),
                "tool_calls_log": logs, "last_node": "execute"}

    result = dict(res["data"])
    result["type"] = params["type"]  # 保留业务动作类型（价保补差用 refund 通道提交）
    audit_id = store.append_audit(
        thread_id=state.get("thread_id") or "th-default",
        approver=str(approval.get("by") or "u_demo"),
        action_type=str(params["type"]),
        original_params={k: pending.get(k) for k in ("action_id", "type", "order_id", "amount", "reason", "rule_cite")},
        edited_params=approval.get("edited_params") if approval.get("decision") == "edited" else None,
        decision=str(approval.get("decision") or "approved"),
        result={"tool_result": result, "final_params": params},
    )
    result["audit_id"] = audit_id
    store.save_idempotency(idem_key, str(pending.get("action_id")), result)
    store.record_metric("executed", 1.0, state.get("trace_id") or "", state.get("thread_id") or "",
                        {"type": params["type"]})
    log_event("executed", action_id=pending.get("action_id"), audit_id=audit_id, amount=params["amount"],
              decision=approval.get("decision"))
    text = execution_success_text(result, audit_id)
    updates = complete_task(state, text, last_node="execute")
    updates.update({
        "action_result": result,
        "audit_id": audit_id,
        "tool_calls_log": logs,
        "active_flow": None,
        "tool_call_count": int(state.get("tool_call_count") or 0) + 1,
    })
    return updates
