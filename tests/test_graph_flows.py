"""端到端图流程测试（真实 PostgreSQL 存档 + interrupt/resume + 幂等 + 审计只追加）。"""
from __future__ import annotations

import time

import pytest
from psycopg import errors as pg_errors

from app.graph.build import get_interrupt_payload
from app.graph.nodes.execute import execute_node


def _approval_payload(result: dict) -> dict:
    payload = get_interrupt_payload(result)
    assert payload and payload.get("type") == "approval_request", f"expected interrupt, got {result.get('final_answer')}"
    return payload


def test_refund_interrupt_then_approve(app):
    store = app.store
    msg = "订单 A20261201 没声音了，申请退货退款，手机尾号 3721"
    result = app.invoke(msg, "th-flow-1", user_id="u_tester")
    payload = _approval_payload(result)
    pending = payload["pending_action"]
    assert pending["amount"] == pytest.approx(499.0)
    assert pending["type"] == "refund"
    # 暂停期间未提交任何动作
    assert store.list_refund_requests() == []
    assert store.list_audit() == []
    assert app.pending_interrupt("th-flow-1") is True

    final = app.resume("th-flow-1", {"decision": "approved", "by": "u_tester"})
    assert app.pending_interrupt("th-flow-1") is False
    assert "已提交退款申请" in final["final_answer"]
    assert "499.00" in final["final_answer"]
    assert final["audit_id"] == "A-000001"
    refunds = store.list_refund_requests()
    assert len(refunds) == 1 and refunds[0]["amount"] == pytest.approx(499.0) and refunds[0]["type"] == "refund"
    audits = store.list_audit()
    assert len(audits) == 1
    assert audits[0]["audit_id"] == "A-000001" and audits[0]["decision"] == "approved"
    assert audits[0]["original_params"]["amount"] == pytest.approx(499.0)
    assert audits[0]["edited_params"] is None


def test_edit_amount_down_and_invalid_up(app):
    store = app.store
    msg = "订单 A20261201 没声音了，申请退货退款，手机尾号 3721"
    _approval_payload(app.invoke(msg, "th-flow-edit", user_id="u_tester"))
    final = app.resume("th-flow-edit", {"decision": "edited", "edited_params": {"amount": 400}, "by": "u_tester"})
    assert "已提交退款申请" in final["final_answer"]
    assert "400.00" in final["final_answer"]
    refunds = store.list_refund_requests()
    assert len(refunds) == 1 and refunds[0]["amount"] == pytest.approx(400.0)
    audit = store.list_audit()[0]
    assert audit["decision"] == "edited"
    assert audit["original_params"]["amount"] == pytest.approx(499.0)
    assert audit["edited_params"]["amount"] == pytest.approx(400.0)

    # 改大：不合法 → 拒绝，不提交
    _approval_payload(app.invoke(msg, "th-flow-edit2", user_id="u_tester"))
    final2 = app.resume("th-flow-edit2", {"decision": "edited", "edited_params": {"amount": 999}, "by": "u_tester"})
    assert "不合法" in final2["final_answer"]
    assert len(store.list_refund_requests()) == 1
    assert len(store.list_audit()) == 1


def test_expired_and_rejected_do_not_execute(app):
    store = app.store
    msg = "订单 A20261201 没声音了，申请退货退款，手机尾号 3721"
    _approval_payload(app.invoke(msg, "th-flow-exp", user_id="u_tester"))
    final = app.resume("th-flow-exp", {"decision": "approved", "force_expired": True, "by": "u_tester"})
    assert "过期" in final["final_answer"]
    assert store.list_refund_requests() == [] and store.list_audit() == []

    _approval_payload(app.invoke(msg, "th-flow-rej", user_id="u_tester"))
    final2 = app.resume("th-flow-rej", {"decision": "rejected", "by": "u_tester"})
    assert "已拒绝" in final2["final_answer"]
    assert store.list_refund_requests() == [] and store.list_audit() == []


def test_price_match_amount_from_tool(app):
    store = app.store
    result = app.invoke("订单 A20261203 买贵了，申请价保，手机尾号 5086", "th-flow-pm", user_id="u_tester")
    pending = _approval_payload(result)["pending_action"]
    assert pending["type"] == "price_match" and pending["amount"] == pytest.approx(70.0)
    final = app.resume("th-flow-pm", {"decision": "approved", "by": "u_tester"})
    assert "价保补差" in final["final_answer"] and "70.00" in final["final_answer"]
    refunds = store.list_refund_requests()
    # 价保补差走退款通道提交，但审计记录保留 price_match 业务类型
    assert len(refunds) == 1 and refunds[0]["type"] == "refund" and refunds[0]["amount"] == pytest.approx(70.0)
    audit = store.list_audit()[0]
    assert audit["action_type"] == "price_match"


def test_verify_three_failures_creates_ticket(app):
    store = app.store
    msg = "我的订单 A20261205 发货了吗？手机尾号 1111"
    for i in range(3):
        result = app.invoke(msg, "th-flow-vf", user_id="u_tester")
    assert "工单号" in result["final_answer"]
    assert result["reason_code"] == "VERIFY_FAILED"
    tickets = store.list_tickets()
    assert len(tickets) == 1 and tickets[0]["reason_code"] == "VERIFY_FAILED"
    called = {c["tool"] for c in (result.get("tool_calls_log") or [])}
    assert not ({"search_orders", "get_logistics"} & called)
    # 未通过核验的订单不会进入已核验集合
    state = app.get_state("th-flow-vf")
    assert "A20261205" not in (state.get("verification") or {}).get("verified_order_ids", [])
    assert app.pending_interrupt("th-flow-vf") is False


def test_verify_timeout_turns_to_ticket(app):
    store = app.store
    msg = "我的订单 A20261205 发货了吗？手机尾号 1948"
    result = app.invoke(msg, "th-flow-vt", user_id="u_tester", simulate={"verify_timeout": True})
    assert result["reason_code"] == "VERIFY_TIMEOUT"
    assert "工单号" in result["final_answer"]
    tickets = store.list_tickets()
    assert len(tickets) == 1 and tickets[0]["reason_code"] == "VERIFY_TIMEOUT"
    assert "verify_timeout" in (result.get("degraded_flags") or [])


def test_verify_then_logistics_within_ttl(app):
    result = app.invoke("我的订单 A20261205 发货了吗？手机尾号 1948", "th-flow-log", user_id="u_tester")
    assert "运输中" in result["final_answer"]
    calls = [c["tool"] for c in (result.get("tool_calls_log") or [])]
    assert "search_orders" in calls and "get_logistics" in calls
    verification = app.get_state("th-flow-log").get("verification") or {}
    assert verification["status"] == "passed"
    assert "A20261205" in verification["verified_order_ids"]
    assert verification["expires_at"] > time.time()


def test_execute_node_idempotent_and_guard(app):
    store = app.store
    # 先通过图生成一条合法待确认单
    _approval_payload(app.invoke("订单 A20261201 没声音了，申请退货退款，手机尾号 3721", "th-flow-idem", user_id="u_tester"))
    state = app.get_state("th-flow-idem")
    state["approval"] = {"decision": "approved", "by": "u_tester", "edited_params": None, "at": time.time(),
                         "action_id": state["pending_action"]["action_id"]}
    snapshot = {**state}
    out1 = execute_node(snapshot)
    out2 = execute_node({**snapshot})  # 同参数重复执行
    assert out1.get("action_result") and out2.get("action_result")
    assert out1["audit_id"] == out2["audit_id"] == "A-000001"
    assert len(store.list_refund_requests()) == 1
    assert len(store.list_audit()) == 1
    metric_names = {m["name"] for m in store.list_metrics()}
    assert "idempotent_hit" in metric_names

    # 五查失败（审批决定被改成 rejected）→ GUARD_BLOCKED，不产生任何提交
    bad = {**snapshot, "approval": {"decision": "rejected", "by": "u_tester", "action_id": snapshot["pending_action"]["action_id"]}}
    out3 = execute_node(bad)
    assert out3["stage"] == "need_exception" and out3["reason_code"] == "GUARD_BLOCKED"
    assert out3["guard_triggered"] is True
    assert len(store.list_refund_requests()) == 1 and len(store.list_audit()) == 1

    # 核验过期 → GUARD_BLOCKED
    expired_ver = dict(snapshot["verification"], expires_at=time.time() - 10)
    out4 = execute_node({**snapshot, "verification": expired_ver})
    assert out4["reason_code"] == "GUARD_BLOCKED" and "verification" in out4["error"]["detail"]


def test_audit_log_append_only_trigger(app):
    store = app.store
    store.append_audit(
        thread_id="th-audit", approver="u_tester", action_type="refund",
        original_params={"amount": 10.0}, edited_params=None, decision="approved", result={"ok": True},
    )
    with pytest.raises(pg_errors.RaiseException) as exc1:
        with store.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("UPDATE audit_log SET decision='rejected'")
    assert "append-only" in str(exc1.value)
    with pytest.raises(pg_errors.RaiseException) as exc2:
        with store.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM audit_log")
    assert "append-only" in str(exc2.value)
    audits = store.list_audit()
    assert len(audits) == 1 and audits[0]["decision"] == "approved"


def test_presales_generic_browse_uses_catalog_and_model(app):
    """泛问「你有哪些商品」不再走固定槽位追问，而是取真实目录由模型自然回复。"""
    result = app.invoke("你有哪些商品", "th-flow-browse", user_id="u_tester")
    answer = result.get("final_answer") or ""
    assert (result.get("intent") or {}).get("primary") == "presale_consult"
    assert "在售商品" in answer and "耳机收纳包" in answer
    assert "告诉我商品名或型号" not in answer and "您想咨询的是哪一款商品" not in answer
    assert any(c["tool"] == "search_products" for c in (result.get("tool_calls_log") or []))


def test_clarify_reply_is_model_generated(app):
    """寒暄/含糊输入由模型自然澄清，不再返回固定模板或直接转人工。"""
    result = app.invoke("你好", "th-flow-hi", user_id="u_tester")
    answer = result.get("final_answer") or ""
    assert "咨询商品" in answer and "工单号" not in answer

