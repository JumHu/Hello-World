"""工具层测试：注册表/权限分级/L2 依赖人工确认/参数校验/业务拒绝/重试降级/核心计算规则。"""
from __future__ import annotations

import pytest

from app.tools.aftersales_tools import register_all_tools
from app.tools.registry import ToolContext, execute_tool, list_tools


@pytest.fixture
def reg(app):
    register_all_tools()
    return app


def test_registry_has_ten_tools(reg):
    names = {t.name for t in list_tools()}
    assert names == {
        "search_products", "get_product_detail", "search_buying_guide", "add_to_cart",
        "search_orders", "get_logistics", "search_after_sale_policy",
        "calc_refund", "submit_refund", "submit_reship",
    }
    assert {t.name for t in list_tools("presales")} == {
        "search_products", "get_product_detail", "search_buying_guide", "add_to_cart",
    }
    assert len(list_tools("aftersales")) == 6


def test_unknown_tool(reg):
    res = execute_tool("no_such_tool", {}, ToolContext())
    assert res["ok"] is False and res["error_code"] == "UNKNOWN_TOOL"


def test_group_permission_denied(reg):
    ctx = ToolContext(allowed_group="presales")
    res = execute_tool("search_orders", {"order_id": "A20261205"}, ctx)
    assert res["ok"] is False and res["error_code"] == "PERMISSION_DENIED"
    assert ctx.tool_calls_log[-1]["tool"] == "search_orders"


def test_invalid_args(reg):
    ctx = ToolContext(allowed_group="presales")
    res = execute_tool("add_to_cart", {"sku": "SKU-EB-101", "quantity": 999}, ctx)
    assert res["ok"] is False and res["error_code"] == "INVALID_ARGS"


def test_business_rejections(reg):
    ctx = ToolContext(allowed_group="presales")
    res = execute_tool("get_product_detail", {"sku": "SKU-NOPE-999"}, ctx)
    assert res["ok"] is False and res["error_code"] == "NOT_FOUND"
    # 把某商品库存清零，再下单 → 库存不足（业务拒绝，不算工具失败）
    reg.store._exec("UPDATE products SET stock_by_size = '{}'::jsonb WHERE sku = %s", ("SKU-AC-401",))
    res = execute_tool("add_to_cart", {"sku": "SKU-AC-401", "quantity": 1}, ctx)
    assert res["ok"] is False and res["error_code"] == "OUT_OF_STOCK"


def test_l2_requires_matching_approval(reg):
    args = {"action_id": "ACT-000001", "order_id": "A20261204", "amount": 78.0, "reason": "测试"}
    # 无确认
    res = execute_tool("submit_refund", args, ToolContext(allowed_group="aftersales"))
    assert res["ok"] is False and res["error_code"] == "PERMISSION_DENIED"
    # 确认的 action_id 不匹配
    res = execute_tool(
        "submit_refund", args,
        ToolContext(allowed_group="aftersales",
                    approval={"decision": "approved", "action_id": "ACT-999999"}),
    )
    assert res["ok"] is False and res["error_code"] == "PERMISSION_DENIED"
    # 被拒绝的决定不算
    res = execute_tool(
        "submit_refund", args,
        ToolContext(allowed_group="aftersales",
                    approval={"decision": "rejected", "action_id": "ACT-000001"}),
    )
    assert res["ok"] is False and res["error_code"] == "PERMISSION_DENIED"
    assert reg.store.list_refund_requests() == []
    # 正确确认 → 成功写入
    res = execute_tool(
        "submit_refund", args,
        ToolContext(allowed_group="aftersales",
                    approval={"decision": "approved", "action_id": "ACT-000001"}),
    )
    assert res["ok"] is True
    assert res["data"]["type"] == "refund" and res["data"]["amount"] == 78.0
    rows = reg.store.list_refund_requests()
    assert len(rows) == 1 and rows[0]["order_id"] == "A20261204"


def test_transient_failure_retries_then_unavailable(reg):
    ctx = ToolContext(allowed_group="aftersales", simulate_failures=["get_logistics"])
    res = execute_tool("get_logistics", {"order_id": "A20261205"}, ctx)
    assert res["ok"] is False and res["error_code"] == "TOOL_UNAVAILABLE"
    assert res["retryable"] is True and res["attempts"] == 3
    assert ctx.tool_calls_log[-1]["attempts"] == 3


def test_phone_args_masked_in_log(reg):
    ctx = ToolContext(allowed_group="aftersales")
    res = execute_tool("search_orders", {"order_id": "A20261205", "phone_last4": "1948"}, ctx)
    assert res["ok"] is True and res["data"]["count"] == 1
    assert ctx.tool_calls_log[-1]["args"]["phone_last4"] == "***"


def test_calc_refund_price_match(reg):
    ctx = ToolContext(allowed_group="aftersales")
    res = execute_tool("calc_refund", {"order_id": "A20261203", "action_type": "price_match"}, ctx)
    assert res["ok"] is True
    data = res["data"]
    assert data["eligible"] is True and data["undecided"] is False
    assert data["amount"] == pytest.approx(70.0)
    assert data["rule_cite"].startswith("asp_")


def test_calc_refund_undecided_and_rules(reg):
    ctx = ToolContext(allowed_group="aftersales")
    # 人为损坏 → 不裁定
    res = execute_tool("calc_refund", {"order_id": "A20261202", "action_type": "refund", "reason": "进水了"},
                       ctx)
    data = res["data"]
    assert data["undecided"] is True and data["eligible"] is False and data["amount"] == 0.0
    # 质量问题在签收 15 天内 → 全额退
    res = execute_tool("calc_refund", {"order_id": "A20261201", "action_type": "refund", "reason": "没声音了"},
                       ctx)
    data = res["data"]
    assert data["eligible"] is True and data["amount"] == pytest.approx(499.0)
    assert data["freight_payer"] == "seller"
    # 签收 16 天、非质量问题 → 超期不可退
    res = execute_tool("calc_refund", {"order_id": "A20261204", "action_type": "refund", "reason": "不想要了"},
                       ctx)
    data = res["data"]
    assert data["eligible"] is False and data["undecided"] is False and data["amount"] == 0.0


def test_search_products_budget_filter(reg):
    ctx = ToolContext(allowed_group="presales")
    res = execute_tool("search_products", {"query": "耳机", "max_price": 200, "use_case": "跑步"}, ctx)
    assert res["ok"] is True
    items = res["data"]["items"]
    assert 1 <= len(items) <= 8
    assert all(i["price"] <= 200 for i in items)
    assert any(i["sku"] == "SKU-EB-101" for i in items)


def test_add_to_cart_persists(reg):
    ctx = ToolContext(allowed_group="presales", thread_id="th-cart-test")
    res = execute_tool("add_to_cart", {"sku": "SKU-EB-101", "quantity": 2}, ctx)
    assert res["ok"] is True
    cart = reg.store.list_cart("th-cart-test")
    assert len(cart) == 1 and cart[0]["qty"] == 2 and cart[0]["sku"] == "SKU-EB-101"
