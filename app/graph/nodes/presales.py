"""售前导购子图：工具检索受控循环（≤5 轮、每轮 ≤2 工具、≤6 次工具），对客回复全部由大模型生成。

缺信息（如“商品咨询”“你有哪些商品”）不再用固定追问模板拦截：先取真实商品目录与选购资料，
由模型基于工具事实自然作答或追问；只有加购这类会产生确定性动作的请求才要求先补齐 sku/数量。
"""
from __future__ import annotations

import time
from typing import Any

from app.graph.common import ask_user, budget_exceeded, complete_task, make_ctx, mark_exception
from app.graph.routing import current_intent, required_slots
from app.graph.state import ShopState
from app.infra.brain import compose_presales_reply
from app.infra.phrasing import followup_question
from app.infra.settings import get_settings
from app.infra.store import get_store
from app.tools.registry import execute_tool

MAX_ROUNDS = 5
MAX_TOOLS_PER_ROUND = 2
MAX_TOOL_CALLS = 6
CATALOG_LIMIT = 12


def _task_text(state: ShopState) -> str:
    intent = current_intent(state)
    if (state.get("intent") or {}).get("primary") == "mixed":
        for task in state.get("task_queue") or []:
            if task.get("intent") == intent:
                return task.get("query") or state.get("sanitized_input") or ""
    return state.get("sanitized_input") or ""


def _search_items(obs: dict[str, Any]) -> list[dict[str, Any]]:
    if obs["name"] != "search_products" or not obs["result"]["ok"]:
        return []
    return ((obs["result"].get("data") or {}).get("items") or [])


def _keyword_items(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按用户原话搜索（query 非空）命中的商品，用于第二轮取详情。"""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for obs in observations:
        if str((obs.get("args") or {}).get("query") or "").strip():
            for item in _search_items(obs):
                if item["sku"] not in seen:
                    seen.add(item["sku"])
                    merged.append(item)
    return merged


def _ranked_items(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """合并所有搜索结果：原话命中优先，其次目录；按 sku 去重。"""
    merged = _keyword_items(observations)
    seen = {it["sku"] for it in merged}
    for obs in observations:
        if not str((obs.get("args") or {}).get("query") or "").strip():
            for item in _search_items(obs):
                if item["sku"] not in seen:
                    seen.add(item["sku"])
                    merged.append(item)
    return merged


def _num(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


def _plan_round(intent: str, round_no: int, slots: dict[str, Any], text: str,
                observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # 预算已由槽位合并层清洗，这里再防御一次
    budget = _num(slots.get("budget"))
    sku = str(slots.get("sku") or "").strip()
    use_case = str(slots.get("use_case") or "").strip()

    if intent == "presale_add_to_cart":
        if round_no == 1:
            return [{"name": "get_product_detail", "args": {"sku": sku}}]
        if round_no == 2 and any(o["name"] == "get_product_detail" and o["result"]["ok"] for o in observations):
            try:
                qty = max(1, int(slots.get("quantity") or 1))
            except (TypeError, ValueError):
                qty = 1
            return [{"name": "add_to_cart", "args": {"sku": sku, "quantity": qty}}]
        return []

    if intent == "presale_stock_promo":
        if sku:
            if round_no == 1:
                return [{"name": "get_product_detail", "args": {"sku": sku}}]
            return []
        if round_no == 1:
            # 目录给模型全量候选，原话关键词搜索拿相关性
            return [
                {"name": "search_products", "args": {"query": "", "max_price": budget,
                                                     "use_case": use_case, "limit": CATALOG_LIMIT}},
                {"name": "search_products", "args": {"query": text[:60], "max_price": budget,
                                                     "use_case": use_case, "limit": 5}},
            ]
        if round_no == 2:
            return [{"name": "get_product_detail", "args": {"sku": it["sku"]}}
                    for it in _keyword_items(observations)[:2]]
        return []

    # presale_recommend：即使原话里提到某款商品，也先看全目录再推荐（不锁定单一 SKU）
    guide_needed = bool(sku or budget or use_case or len(text.strip()) > 8)
    if intent == "presale_recommend":
        if round_no == 1:
            calls = [{"name": "search_products", "args": {"query": "", "max_price": budget,
                                                          "use_case": use_case, "limit": CATALOG_LIMIT}}]
            if guide_needed:
                guide_query = f"{use_case} {int(budget)}元 选购指南".strip() if budget else text[:80]
                calls.append({"name": "search_buying_guide", "args": {"query": guide_query, "top_k": 3}})
            return calls
        if round_no == 2:
            return [{"name": "search_products", "args": {"query": text[:60], "max_price": budget,
                                                         "use_case": use_case, "limit": 5}}]
        if round_no == 3:
            return [{"name": "get_product_detail", "args": {"sku": it["sku"]}}
                    for it in _keyword_items(observations)[:2]]
        return []

    # presale_consult
    if round_no == 1:
        if sku:
            return [
                {"name": "get_product_detail", "args": {"sku": sku}},
                {"name": "search_buying_guide", "args": {"query": text[:80], "top_k": 3}},
            ]
        calls = [{"name": "search_products", "args": {"query": "", "max_price": budget,
                                                      "use_case": use_case, "limit": CATALOG_LIMIT}}]
        if guide_needed:
            calls.append({"name": "search_buying_guide", "args": {"query": text[:80], "top_k": 3}})
        return calls
    if round_no == 2:
        if sku:
            return []
        return [{"name": "search_products", "args": {"query": text[:60], "max_price": budget,
                                                     "use_case": use_case, "limit": 5}}]
    if round_no == 3:
        if sku:
            return []
        return [{"name": "get_product_detail", "args": {"sku": it["sku"]}}
                for it in _keyword_items(observations)[:2]]
    return []


def _llm_write(intent: str, text: str, slots: dict[str, Any], facts: dict[str, Any],
               guide_chunks: list[dict[str, Any]], history: list[dict[str, str]], store) -> dict[str, Any]:
    gen = compose_presales_reply(
        user_text=text, intent=intent, slots=slots, facts=facts, guide_chunks=guide_chunks,
        history=history, doc_type="buying_guide", store=store,
    )
    return {
        "text": gen["answer"],
        "citations": gen["citations"],
        "tokens": int(gen.get("tokens_in", 0)) + int(gen.get("tokens_out", 0)),
    }


def _compose(intent: str, slots: dict[str, Any], text: str, observations: list[dict[str, Any]],
             store, history: list[dict[str, str]]) -> dict[str, Any]:
    """把工具返回的商品目录 / 详情 / 选购资料交给大模型，生成自然回复（不再由代码拼固定追问）。"""
    citations: list[str] = []
    product_result: dict[str, Any] = {"type": intent}
    degraded: list[str] = []

    if intent == "presale_add_to_cart":
        cart = next((o["result"] for o in observations if o["name"] == "add_to_cart"), None)
        if cart is None:
            degraded.append("tool_degraded")
            return {"text": "系统暂时无法操作购物车，请稍后再试。", "citations": [],
                    "product_result": product_result, "degraded": degraded, "tokens": 0}
        if cart["ok"]:
            data = cart["data"]
            text_out = (f"已将 {data['qty']} 件「{data.get('name', data['sku'])}」（{data['sku']}）加入购物车"
                        f"（购物车编号 {data['cart_id']}）。尚未下单付款，随时可以撤销；如需下单请到官方下单页操作。")
            product_result.update({"cart": data})
            return {"text": text_out, "citations": [], "product_result": product_result,
                    "degraded": degraded, "tokens": 0}
        code = cart.get("error_code")
        if code == "INVALID_ARGS":
            text_out = "单次最多加购 5 件（数量需在 1 到 5 之间），请调整数量后再告诉我。"
        elif code == "OUT_OF_STOCK":
            text_out = cart.get("error", "库存不足，暂时无法加购。")
        else:
            degraded.append("tool_degraded")
            text_out = "购物车系统暂时不可用，请稍后再试。"
        return {"text": text_out, "citations": [], "product_result": product_result,
                "degraded": degraded, "tokens": 0}

    failed = [o for o in observations if not o["result"]["ok"]]
    if failed:
        degraded.append("tool_degraded")
    if observations and len(failed) == len(observations):
        return {"text": "商品查询服务暂时不可用，请稍后再试，或转人工帮您处理。", "citations": [],
                "product_result": product_result, "degraded": degraded, "tokens": 0}

    items = _ranked_items(observations)
    details: dict[str, dict] = {}
    for obs in observations:
        if obs["name"] == "get_product_detail" and obs["result"]["ok"]:
            product = (obs["result"].get("data") or {}).get("product")
            if product:
                details[product["sku"]] = product
    if not items and details:
        items = [{"sku": p["sku"], "name": p["name"], "price": p["price"],
                  "category": p.get("category", ""), "promo": p.get("promo", "无")}
                 for p in details.values()]

    guide_chunks: list[dict[str, Any]] = []
    has_specific_sku = bool(str(slots.get("sku") or "").strip())
    for obs in observations:
        if obs["name"] == "search_buying_guide" and obs["result"]["ok"]:
            data = obs["result"].get("data") or {}
            # 具体商品咨询保底带资料；泛问场景只采用命中度足够的片段，避免硬塞无关引用
            if has_specific_sku or not data.get("no_answer"):
                guide_chunks.extend(data.get("chunks") or [])

    customer_request = {
        k: slots.get(k) for k in ("sku", "budget", "use_case", "size", "quantity")
        if slots.get(k) not in (None, "")
    }
    facts = {
        "intent": intent,
        "user_question": text,
        "customer_request": customer_request,
        "matched_products": items[:CATALOG_LIMIT],
        "product_details": list(details.values()),
    }
    gen = _llm_write(intent, text, slots, facts, guide_chunks, history, store)
    citations = gen["citations"]
    product_result.update({
        "items": items[:2],
        "details": list(details.values()),
        "citations": citations,
        "catalog_size": len(items),
    })
    return {"text": gen["text"], "citations": citations, "product_result": product_result,
            "degraded": degraded, "tokens": gen["tokens"]}


def presales_node(state: ShopState) -> dict:
    store = get_store()
    intent = current_intent(state)
    text = _task_text(state)
    slots = dict(state.get("slots") or {})
    missing = required_slots(intent, slots)
    rounds_map = dict(state.get("as_prep_rounds") or {})
    if missing:
        asked = int(rounds_map.get(intent, 0))
        if asked >= 2:
            return {**mark_exception(state, "INTENT_UNCLEAR", detail=f"missing_slots={missing}"),
                    "missing_slots": missing, "last_node": "presales"}
        rounds_map[intent] = asked + 1
        return ask_user(state, followup_question(missing), "awaiting_slots", missing_slots=missing,
                        as_prep_rounds=rounds_map, active_task=intent, last_node="presales")

    if budget_exceeded(state):
        return {**mark_exception(state, "BUDGET_EXCEEDED", detail="presales budget exceeded before start"),
                "last_node": "presales"}

    ctx = make_ctx(state, "presales")
    observations: list[dict[str, Any]] = []
    rounds = 0
    tool_calls = 0
    truncated = False
    started = time.time()
    while rounds < MAX_ROUNDS and tool_calls < MAX_TOOL_CALLS:
        if time.time() - started > get_settings().presales_wall_clock_s or budget_exceeded(state):
            truncated = True
            break
        rounds += 1
        calls = _plan_round(intent, rounds, slots, text, observations)
        if not calls:
            break
        for call in calls[:MAX_TOOLS_PER_ROUND]:
            if tool_calls >= MAX_TOOL_CALLS:
                break
            res = execute_tool(call["name"], call["args"], ctx)
            tool_calls += 1
            observations.append({"name": call["name"], "args": call["args"], "result": res})

    history = list(state.get("messages") or [])[:-1][-6:]
    composed = _compose(intent, slots, text, observations, store, history)
    final_text = composed["text"]
    if truncated:
        final_text += "\n（已达到本次查询的步数或时间上限，以上为已查到的部分结论）"
    degraded = list(state.get("degraded_flags") or [])
    for flag in composed["degraded"]:
        if flag not in degraded:
            degraded.append(flag)

    updates = complete_task(state, final_text, last_node="presales")
    updates.update({
        "active_flow": None,
        "product_result": composed["product_result"],
        "citations": composed["citations"],
        "tool_calls_log": list(state.get("tool_calls_log") or []) + ctx.tool_calls_log,
        "steps": int(state.get("steps") or 0) + rounds,
        "tool_call_count": int(state.get("tool_call_count") or 0) + tool_calls,
        "presales_rounds": rounds,
        "tokens_used": int(state.get("tokens_used") or 0) + int(composed["tokens"]),
        "degraded_flags": degraded,
        "kb_chunks": [c for o in observations if o["name"] == "search_buying_guide" and o["result"]["ok"]
                      for c in ((o["result"].get("data") or {}).get("chunks") or [])],
    })
    if budget_exceeded(state) and not observations:
        return {**mark_exception(state, "BUDGET_EXCEEDED", detail="presales budget exceeded"),
                "last_node": "presales"}
    return updates
