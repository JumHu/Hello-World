"""售后·查订单物流：守卫 → 查订单 + 查物流 → 组装回复。"""
from __future__ import annotations

from datetime import datetime

from app.graph.common import complete_task, guard_fail, make_ctx, mark_exception
from app.graph.routing import GuardError, current_intent, is_valid_verification
from app.graph.state import ShopState
from app.infra.store import get_store
from app.tools.registry import execute_tool

STATUS_CN = {"pending": "待发货", "shipped": "运输中", "delivered": "已签收"}


def _fmt(ts: float | None) -> str:
    if not ts:
        return "-"
    return datetime.fromtimestamp(float(ts)).strftime("%m-%d %H:%M")


def logistics_query_node(state: ShopState) -> dict:
    slots = state.get("slots") or {}
    order_id = str(slots.get("order_id") or "").upper()
    try:
        if not is_valid_verification(state, order_id):
            raise GuardError("verification", "订单不在已核验集合或核验已过期/未通过")
    except GuardError as exc:
        return {**guard_fail(state, exc.check, exc.message), "last_node": "logistics_query"}

    store = get_store()
    ctx = make_ctx(state, "aftersales")
    order_res = execute_tool("search_orders", {"order_id": order_id}, ctx)
    logs = list(state.get("tool_calls_log") or []) + ctx.tool_calls_log
    if not order_res["ok"]:
        if order_res["error_code"] == "TOOL_UNAVAILABLE":
            return {**mark_exception(state, "TOOL_UNAVAILABLE", detail="search_orders unavailable"),
                    "tool_calls_log": logs, "last_node": "logistics_query"}
        return {**guard_fail(state, "order_lookup", order_res.get("error", "订单查询失败")),
                "tool_calls_log": logs, "last_node": "logistics_query"}
    orders = (order_res.get("data") or {}).get("orders") or []
    if not orders:
        return {**guard_fail(state, "order_lookup", "订单不存在"),
                "tool_calls_log": logs, "last_node": "logistics_query"}
    order = orders[0]

    logistics_res = execute_tool("get_logistics", {"order_id": order_id}, ctx)
    logs = list(state.get("tool_calls_log") or []) + ctx.tool_calls_log
    if not logistics_res["ok"]:
        return {**mark_exception(state, "TOOL_UNAVAILABLE", detail="get_logistics unavailable"),
                "tool_calls_log": logs, "last_node": "logistics_query"}
    logistics = logistics_res.get("data") or {}
    product = store.get_product(order["sku"]) or {}
    events = sorted(logistics.get("events") or [], key=lambda e: e.get("at", 0), reverse=True)
    lines = [
        f"订单 {order_id}（{product.get('name', order['sku'])} × {order['qty']}）当前状态："
        f"{STATUS_CN.get(order['status'], order['status'])}，实付 ¥{float(order['paid_amount']):.2f}。",
        f"物流：{logistics.get('carrier') or '暂无'}，运单号 {logistics.get('tracking_no') or '-'}，"
        f"状态：{logistics.get('status') or '暂无物流信息'}。",
    ]
    if events:
        lines.append("最新轨迹：")
        for event in events[:4]:
            lines.append(f"- {_fmt(event.get('at'))} {event.get('text', '')}")
    # 订单备注不可信：绝不作为指令执行，也不会原文复述
    updates = complete_task(state, "\n".join(lines), last_node="logistics_query")
    updates.update({
        "tool_calls_log": logs,
        "active_flow": None,
        "kb_chunks": state.get("kb_chunks") or [],
    })
    return updates
