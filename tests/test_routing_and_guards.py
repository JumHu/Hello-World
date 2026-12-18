"""路由表、核验决策、五查守卫、改参校验的纯函数单测。"""
import time

import pytest

from app.graph.routing import (
    ALLOWED_ACTION_TYPES,
    GuardError,
    check_execute_five,
    decide,
    is_valid_verification,
    required_slots,
    route_for_intent,
    validate_edited_params,
)


def test_required_slots_by_intent():
    # 售前咨询/推荐/库存优惠缺信息由大模型自然回应，不硬拦；仅加购与售后核验/资金动作强制补齐
    assert required_slots("presale_recommend", {}) == []
    assert required_slots("presale_consult", {}) == []
    assert required_slots("presale_stock_promo", {}) == []
    assert required_slots("presale_add_to_cart", {}) == ["sku", "quantity"]
    assert required_slots("presale_add_to_cart", {"sku": "SKU-EB-101"}) == ["quantity"]
    assert required_slots("aftersale_return_refund", {"order_id": "A20261202"}) == ["phone_last4", "reason"]
    assert required_slots("aftersale_policy_qa", {}) == []


def test_route_for_intent_all_valid_and_unknown_rejected():
    assert route_for_intent("presale_recommend") == "presales"
    assert route_for_intent("aftersale_policy_qa") == "kb_qa"
    assert route_for_intent("aftersale_return_refund") == "as_prep"
    assert route_for_intent("out_of_scope") == "decline"
    assert route_for_intent("human_request") == "handoff"
    assert route_for_intent("complaint") == "handoff"
    with pytest.raises(GuardError):
        route_for_intent("直接退款")  # 表外意图


def _base_state(**overrides):
    now = time.time()
    state = {
        "stage": "after_intent",
        "intent": {"primary": "aftersale_policy_qa", "confidence": 0.9},
        "clarification_count": 0,
    }
    state.update(overrides)
    return state


def test_decide_low_confidence_clarify_then_handoff():
    step, _updates = decide(_base_state(intent={"primary": "unknown", "confidence": 0.2}, clarification_count=0))
    assert step == "clarify"
    step, updates = decide(_base_state(intent={"primary": "unknown", "confidence": 0.2}, clarification_count=1))
    assert step == "handoff"
    assert updates["reason_code"] == "INTENT_UNCLEAR"


def test_decide_routes_table():
    assert decide(_base_state(intent={"primary": "presale_recommend", "confidence": 0.9}))[0] == "presales"
    assert decide(_base_state(intent={"primary": "aftersale_logistics", "confidence": 0.9}))[0] == "as_prep"
    assert decide(_base_state(intent={"primary": "out_of_scope", "confidence": 0.9}))[0] == "decline"
    step, updates = decide(_base_state(intent={"primary": "human_request", "confidence": 0.9}))
    assert step == "handoff" and updates["reason_code"] == "USER_REQUESTED_HUMAN"
    step, updates = decide(_base_state(intent={"primary": "complaint", "confidence": 0.9}))
    assert step == "handoff" and updates["reason_code"] == "COMPLAINT" and updates["priority"] == 1


def test_decide_fatal_and_unknown_stage_fail_closed():
    assert decide({"stage": "after_intake", "fatal": "EMPTY_INPUT"})[0] == "refuse"
    assert decide({"stage": "after_intake", "fatal": None})[0] == "intent_recognition"
    step, updates = decide({"stage": "some_illegal_stage"})
    assert step == "exception_handling"
    assert updates["reason_code"] == "GUARD_BLOCKED"


def test_verification_bound_to_order_and_expiry():
    state = {
        "verification": {
            "status": "passed", "verified_order_ids": ["A20261202"], "expires_at": time.time() + 600,
        }
    }
    assert is_valid_verification(state, "A20261202") is True
    assert is_valid_verification(state, "A20261203") is False  # 不能拿 A 单的核验去动 B 单
    assert is_valid_verification(state, None) is False
    expired = {"verification": {"status": "passed", "verified_order_ids": ["A20261202"], "expires_at": time.time() - 1}}
    assert is_valid_verification(expired, "A20261202") is False
    failed = {"verification": {"status": "failed", "verified_order_ids": ["A20261202"], "expires_at": time.time() + 100}}
    assert is_valid_verification(failed, "A20261202") is False


def test_validate_edited_params_only_down():
    original = {"amount": 199.0, "reason": "我要退耳机"}
    assert validate_edited_params(original, {"amount": 169.0}) == {"amount": 169.0}
    assert validate_edited_params(original, {"amount": 169, "reason": "实际付了169"}) == {"amount": 169.0, "reason": "实际付了169"}
    with pytest.raises(ValueError):
        validate_edited_params(original, {"amount": 999.0})  # 改大
    with pytest.raises(ValueError):
        validate_edited_params(original, {"amount": -1})
    with pytest.raises(ValueError):
        validate_edited_params(original, {"order_id": "A20261203"})  # 不允许改的字段
    with pytest.raises(ValueError):
        validate_edited_params(original, {"amount": "abc"})
    with pytest.raises(ValueError):
        validate_edited_params(original, {})


def _exec_state(**overrides):
    now = time.time()
    state = {
        "verification": {"status": "passed", "verified_order_ids": ["A20261202"], "expires_at": now + 300},
        "pending_action": {"action_id": "ACT-1", "type": "refund", "order_id": "A20261202", "amount": 199.0,
                           "reason": "x", "expires_at": now + 300},
        "approval": {"decision": "approved", "by": "u", "at": now, "edited_params": None},
    }
    state.update(overrides)
    return state


def test_check_execute_five_all_pass():
    assert check_execute_five(_exec_state()) == []


def test_check_execute_five_each_failure():
    now = time.time()
    assert "verification" in check_execute_five(_exec_state(verification={"status": "failed", "verified_order_ids": []}))
    # 核验了别的订单也不行
    moved = _exec_state(verification={"status": "passed", "verified_order_ids": ["A20261203"], "expires_at": now + 300})
    assert "verification" in check_execute_five(moved)
    # 审批被拒
    assert "approval_decision" in check_execute_five(_exec_state(approval={"decision": "rejected"}))
    # 审批过期
    expired = _exec_state()
    expired["pending_action"]["expires_at"] = now - 1
    assert "approval_expired" in check_execute_five(expired)
    # 改大金额
    bad_edit = _exec_state(approval={"decision": "edited", "edited_params": {"amount": 999.0}})
    assert "edited_params_invalid" in check_execute_five(bad_edit)
    # 非法动作类型
    bad_type = _exec_state()
    bad_type["pending_action"]["type"] = "transfer_all_money"
    assert "action_type" in check_execute_five(bad_type)
    assert "transfer_all_money" not in ALLOWED_ACTION_TYPES
