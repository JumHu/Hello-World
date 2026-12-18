"""kb_qa：售后规则问答固定 RAG 链（检索 → 生成带引用 → 引用校验 → 拒答/转人工）。"""
from __future__ import annotations

from app.graph.common import budget_exceeded, complete_task, mark_exception
from app.graph.state import ShopState
from app.infra.brain import generate_kb_answer
from app.infra.settings import get_settings
from app.infra.store import get_store
from app.rag.embedder import EmbeddingError
from app.rag.retriever import retrieve


_REWRITE_STOP = ["尺码", "怎么选", "怎么挑", "哪个好", "推荐", "预算", "有货吗", "多少钱"]


def _policy_query(text: str, state: ShopState, store) -> str:
    """规则问答的轻量查询改写：去掉商品名、型号与售前措辞，让售后规则库检索聚焦规则问题。"""
    import re

    q = text
    sku = (state.get("slots") or {}).get("sku")
    if sku:
        product = store.get_product(sku)
        if product:
            q = q.replace(product["name"], " ")
            for seg in re.findall(r"[\u4e00-\u9fff]{2,}", product["name"]):
                q = q.replace(seg, " ")
        q = q.replace(sku, " ")
    for word in _REWRITE_STOP:
        q = q.replace(word, " ")
    q = re.sub(r"[A-Za-z]+\s*\d*", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or text


def kb_qa_node(state: ShopState) -> dict:
    store = get_store()
    text = _policy_query(state.get("sanitized_input") or "", state, store)
    degraded = list(state.get("degraded_flags") or [])
    if budget_exceeded(state):
        return {**mark_exception(state, "BUDGET_EXCEEDED", detail="kb_qa budget exceeded"),
                "last_node": "kb_qa"}
    try:
        result = retrieve(store, text, "after_sale_policy", top_k=5)
    except EmbeddingError:
        # 嵌入模型未配置/不一致/调用失败属于配置或基础设施错误，向上抛给 API 返回 503，
        # 不能伪装成"规则没写清楚"去开转人工工单
        raise
    except Exception as exc:  # noqa: BLE001 其他检索异常 → 规则类问题不能瞎答，转人工
        if "retrieval_unavailable" not in degraded:
            degraded.append("retrieval_unavailable")
        return {**mark_exception(state, "RULE_UNDECIDED", detail=f"retrieval failed: {exc}"),
                "degraded_flags": degraded, "last_node": "kb_qa"}
    chunks = result["chunks"]
    gen = generate_kb_answer(text, chunks, "after_sale_policy", store, no_answer=result["no_answer"])
    tokens = int(state.get("tokens_used") or 0) + int(gen.get("tokens_in", 0)) + int(gen.get("tokens_out", 0))
    if gen["no_basis"]:
        return {
            **mark_exception(state, "RULE_UNDECIDED", detail="no supporting policy evidence"),
            "degraded_flags": degraded,
            "tokens_used": tokens,
            "kb_chunks": chunks[:3],
            "last_node": "kb_qa",
        }
    updates = complete_task(state, gen["answer"], last_node="kb_qa")
    updates.update({
        "citations": gen["citations"],
        "kb_chunks": chunks[:5],
        "tokens_used": tokens,
        "degraded_flags": degraded,
        "active_flow": None,
    })
    return updates
