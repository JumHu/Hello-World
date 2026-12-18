"""售后 6 个工具：search_orders / get_logistics / search_after_sale_policy / calc_refund / submit_refund / submit_reship。"""
from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from app.infra.store import Store, now_ts
from app.rag.retriever import retrieve
from app.tools.registry import ToolBusinessError, ToolContext, ToolSpec, list_tools, register

SEVEN_DAYS = 7 * 86400
QUALITY_DAYS = 15 * 86400

QUALITY_WORDS = ["坏", "故障", "无法开机", "开不了机", "开不了", "没声音", "无声", "充电异常", "失灵", "质量"]
HUMAN_DAMAGE_WORDS = ["人为", "进水", "摔", "压坏", "挤压", "拆机", "私自"]


class SearchOrdersArgs(BaseModel):
    order_id: str | None = Field(default=None, min_length=4, max_length=32, description="订单号，如 A20261201")
    phone_last4: str | None = Field(default=None, pattern=r"^\d{4}$", description="下单手机尾号四位")


def search_orders(args: SearchOrdersArgs, ctx: ToolContext, store: Store) -> dict:
    if args.order_id:
        order = store.get_order(args.order_id)
        orders = [order] if order else []
    elif args.phone_last4:
        orders = store.find_orders_by_last4(args.phone_last4)
    else:
        raise ToolBusinessError("INVALID_ARGS", "需要提供 order_id 或 phone_last4")
    cleaned = []
    for o in orders:
        if args.phone_last4 and o.get("phone_last4") != args.phone_last4:
            continue
        cleaned.append({
            "order_id": o["order_id"], "sku": o["sku"], "qty": o["qty"], "paid_amount": o["paid_amount"],
            "paid_at": o["paid_at"], "status": o["status"], "delivered_at": o["delivered_at"],
            "price_protection_until": o["price_protection_until"], "note": o.get("note", ""),
        })
    return {"orders": cleaned, "count": len(cleaned)}


class LogisticsArgs(BaseModel):
    order_id: str = Field(min_length=4, max_length=32)


def get_logistics(args: LogisticsArgs, ctx: ToolContext, store: Store) -> dict:
    order = store.get_order(args.order_id)
    if not order:
        raise ToolBusinessError("NOT_FOUND", "订单不存在")
    logistics = store.get_logistics(args.order_id)
    if not logistics:
        return {"order_id": args.order_id, "carrier": "", "tracking_no": "", "status": "暂无物流信息", "events": []}
    return {
        "order_id": args.order_id, "carrier": logistics["carrier"], "tracking_no": logistics["tracking_no"],
        "status": logistics["status"], "events": logistics["events"],
    }


class AfterSalePolicyArgs(BaseModel):
    query: str = Field(min_length=1, max_length=80)
    top_k: int = Field(default=3, ge=1, le=5)


def search_after_sale_policy(args: AfterSalePolicyArgs, ctx: ToolContext, store: Store) -> dict:
    result = retrieve(store, args.query, "after_sale_policy", top_k=args.top_k)
    chunks = [
        {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "heading": c["heading"],
         "content": c["content"], "score": round(c["rrf"], 4)}
        for c in result["chunks"]
    ]
    return {"chunks": chunks, "no_answer": result["no_answer"], "doc_type": "after_sale_policy"}


class CalcRefundArgs(BaseModel):
    order_id: str = Field(min_length=4, max_length=32)
    action_type: Literal["refund", "reship", "price_match"] = "refund"
    reason: str = Field(default="", max_length=300)


def _cite(store: Store, chunk_id: str) -> str:
    chunk = store.get_chunk(chunk_id)
    return chunk["content"].split("\n", 1)[-1][:120] if chunk else ""


def calc_refund(args: CalcRefundArgs, ctx: ToolContext, store: Store) -> dict:
    """金额与规则判定的唯一来源：模型不许算数、不许改数。"""
    order = store.get_order(args.order_id)
    if not order:
        raise ToolBusinessError("NOT_FOUND", "订单不存在")
    product = store.get_product(order["sku"])
    if not product:
        raise ToolBusinessError("NOT_FOUND", "订单对应商品不存在")
    now = now_ts()
    base = {
        "order_id": order["order_id"], "action_type": args.action_type, "currency": "CNY",
        "paid_amount": float(order["paid_amount"]), "current_price": float(product["price"]),
        "product_name": product["name"], "qty": int(order["qty"]),
    }
    reason = args.reason or ""

    if args.action_type == "price_match":
        pp_until = order.get("price_protection_until")
        if not pp_until or now > pp_until:
            return {**base, "eligible": False, "undecided": False, "amount": 0.0,
                    "rule_title": "价保期限已过", "rule_cite": "asp_price_protection#c1",
                    "rule_excerpt": _cite(store, "asp_price_protection#c1"),
                    "explanation": "该订单已超过价保期，无法申请补差价。"}
        unit_paid = float(order["paid_amount"]) / int(order["qty"])
        diff = round((unit_paid - float(product["price"])) * int(order["qty"]), 2)
        if diff < 1:
            return {**base, "eligible": False, "undecided": False, "amount": 0.0,
                    "rule_title": "当前售价未低于实付价", "rule_cite": "asp_price_protection#c1",
                    "rule_excerpt": _cite(store, "asp_price_protection#c1"),
                    "explanation": "当前售价不低于您的实付价，不满足价保补差条件。"}
        return {**base, "eligible": True, "undecided": False, "amount": diff,
                "rule_title": "价保补差（15天内降价）", "rule_cite": "asp_price_protection#c0",
                "rule_excerpt": _cite(store, "asp_price_protection#c0"),
                "explanation": f"按实付金额 {order['paid_amount']:.2f} 元与当前售价 {product['price']:.2f} 元的差额计算，可补差价 {diff:.2f} 元。"}

    # refund / reship
    if any(word in reason for word in HUMAN_DAMAGE_WORDS):
        return {**base, "eligible": False, "undecided": True, "amount": 0.0,
                "rule_title": "疑似人为损坏，需人工检测认定", "rule_cite": "asp_quality#c1",
                "rule_excerpt": _cite(store, "asp_quality#c1"),
                "explanation": "人为损坏需要人工检测认定，系统无法直接判定。"}
    is_quality = any(word in reason for word in QUALITY_WORDS)
    if is_quality:
        delivered = order.get("delivered_at")
        if delivered and now - delivered <= QUALITY_DAYS:
            amount = round(float(order["paid_amount"]), 2) if args.action_type == "refund" else 0.0
            return {**base, "eligible": True, "undecided": False, "amount": amount,
                    "rule_title": "质量问题退换（签收15天内）", "rule_cite": "asp_quality#c0",
                    "rule_excerpt": _cite(store, "asp_quality#c0"), "freight_payer": "seller",
                    "explanation": "签收 15 天内出现性能故障，可申请退货退款或换货，运费由商家承担，按实付金额全额退款。"}
        return {**base, "eligible": False, "undecided": False, "amount": 0.0,
                "rule_title": "超出质量问题退换时效", "rule_cite": "asp_quality#c0",
                "rule_excerpt": _cite(store, "asp_quality#c0"),
                "explanation": "已超过签收后 15 天的质量问题退换时效。"}

    delivered = order.get("delivered_at")
    if order.get("status") == "delivered" and delivered and now - delivered <= SEVEN_DAYS:
        amount = round(float(order["paid_amount"]), 2) if args.action_type == "refund" else 0.0
        return {**base, "eligible": True, "undecided": False, "amount": amount,
                "rule_title": "7天无理由退换（签收次日起7天内）", "rule_cite": "asp_return#c0",
                "rule_excerpt": _cite(store, "asp_return#c0"), "freight_payer": "buyer",
                "explanation": "签收后 7 天内且商品完好，可申请无理由退换；非质量问题退货运费由买家承担。"}
    return {**base, "eligible": False, "undecided": False, "amount": 0.0,
            "rule_title": "超出7天无理由退换期限", "rule_cite": "asp_return#c0",
            "rule_excerpt": _cite(store, "asp_return#c0"),
            "explanation": "已超过签收次日起 7 天的无理由退换期限，无法按无理由申请。"}


class SubmitRefundArgs(BaseModel):
    action_id: str = Field(min_length=4, max_length=40)
    order_id: str = Field(min_length=4, max_length=32)
    amount: float = Field(ge=0, le=100000)
    reason: str = Field(default="", max_length=300)


def submit_refund(args: SubmitRefundArgs, ctx: ToolContext, store: Store) -> dict:
    order = store.get_order(args.order_id)
    if not order:
        raise ToolBusinessError("NOT_FOUND", "订单不存在")
    store.insert_refund_request(args.action_id, args.order_id, "refund", args.amount, args.reason, "submitted")
    return {"action_id": args.action_id, "order_id": args.order_id, "type": "refund",
            "amount": round(args.amount, 2), "status": "submitted", "submitted_at": now_ts(),
            "message": "退款申请已提交（演示环境为本地 mock，不会产生真实资金变动）"}


class SubmitReshipArgs(BaseModel):
    action_id: str = Field(min_length=4, max_length=40)
    order_id: str = Field(min_length=4, max_length=32)
    reason: str = Field(default="", max_length=300)


def submit_reship(args: SubmitReshipArgs, ctx: ToolContext, store: Store) -> dict:
    order = store.get_order(args.order_id)
    if not order:
        raise ToolBusinessError("NOT_FOUND", "订单不存在")
    store.insert_refund_request(args.action_id, args.order_id, "reship", 0.0, args.reason, "submitted")
    return {"action_id": args.action_id, "order_id": args.order_id, "type": "reship",
            "amount": 0.0, "status": "submitted", "submitted_at": now_ts(),
            "message": "换货申请已提交（演示环境为本地 mock）"}


def register_aftersales_tools() -> None:
    register(ToolSpec(
        name="search_orders", group="aftersales", level="L0",
        description="按订单号或下单手机尾号查询订单摘要（订单号、商品、实付金额、状态、时间、备注）。",
        params_model=SearchOrdersArgs, fn=search_orders,
    ))
    register(ToolSpec(
        name="get_logistics", group="aftersales", level="L0",
        description="查询订单的物流承运商、运单号、当前状态与轨迹事件。",
        params_model=LogisticsArgs, fn=get_logistics,
    ))
    register(ToolSpec(
        name="search_after_sale_policy", group="aftersales", level="L0",
        description="检索售后规则知识库（退换、运费、拆封、价保、质量问题、时效例外），返回带 chunk_id 的片段。",
        params_model=AfterSalePolicyArgs, fn=search_after_sale_policy,
    ))
    register(ToolSpec(
        name="calc_refund", group="aftersales", level="L0",
        description="按订单与售后类型计算是否可退/可换/可补差、金额（原样给出）、依据规则与引用 chunk。金额只能来自本工具。",
        params_model=CalcRefundArgs, fn=calc_refund,
    ))
    register(ToolSpec(
        name="submit_refund", group="aftersales", level="L2",
        description="提交退款申请（mock 写本地表）。仅允许在人工确认通过后由 execute 节点调用。",
        params_model=SubmitRefundArgs, fn=submit_refund,
    ))
    register(ToolSpec(
        name="submit_reship", group="aftersales", level="L2",
        description="提交换货申请（mock 写本地表）。仅允许在人工确认通过后由 execute 节点调用。",
        params_model=SubmitReshipArgs, fn=submit_reship,
    ))


def register_all_tools() -> None:
    from app.tools.presales_tools import register_presales_tools

    if not list_tools("presales"):
        register_presales_tools()
    if not list_tools("aftersales"):
        register_aftersales_tools()
