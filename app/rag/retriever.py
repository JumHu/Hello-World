"""混合检索：BM25 + 向量余弦 → RRF 融合 → top_k；doc_type 物理过滤，两库不串。"""
from __future__ import annotations

import math
from typing import Any

from app.infra.store import Store
from app.rag.chunker import tokenize
from app.rag.embedder import EmbeddingMismatchError, cosine, embed_query, get_embedding_config

RRF_K = 60
MIN_VECTOR_SCORE = 0.21
MIN_BM25_SCORE = 2.2


def _bm25_rank(query_tokens: list[str], chunks: list[dict[str, Any]]) -> list[tuple[str, float]]:
    if not chunks:
        return []
    tokenized = [c.get("tokens") or tokenize(c["content"]) for c in chunks]
    n = len(chunks)
    avgdl = sum(len(t) for t in tokenized) / n or 1.0
    df: dict[str, int] = {}
    for tokens in tokenized:
        for token in set(tokens):
            df[token] = df.get(token, 0) + 1
    k1, b = 1.5, 0.75
    scored: list[tuple[str, float]] = []
    q_terms = [t for t in query_tokens if len(t) >= 2] or query_tokens
    for chunk, tokens in zip(chunks, tokenized):
        tf_map: dict[str, int] = {}
        for t in tokens:
            tf_map[t] = tf_map.get(t, 0) + 1
        score = 0.0
        for term in set(q_terms):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = math.log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * len(tokens) / avgdl))
        scored.append((chunk["chunk_id"], score))
    return sorted(scored, key=lambda x: x[1], reverse=True)


def _vector_rank(query_vec: list[float], chunks: list[dict[str, Any]]) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for chunk in chunks:
        vec = chunk.get("vector") or []
        scored.append((chunk["chunk_id"], cosine(query_vec, vec)))
    return sorted(scored, key=lambda x: x[1], reverse=True)


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = RRF_K) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _score) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def retrieve(store: Store, query: str, doc_type: str, top_k: int = 5) -> dict[str, Any]:
    """返回 {chunks, no_answer, degraded, top_vector, top_bm25, coverage, cache}；只在该 doc_type 内检索。

    检索向量与库内向量必须来自同一嵌入模型（缓存 key 也带模型名，避免换模型后命中旧缓存）。
    """
    from app.infra.cache import _hash_key, get_cache

    cfg = get_embedding_config()
    cache = get_cache()
    norm_query = " ".join((query or "").split()).lower()
    cache_key = (
        f"rag:{cache.namespace_version('rag')}:{doc_type}:{top_k}:"
        f"{cfg.provider}:{cfg.model}:{_hash_key(norm_query)}"
    )
    cached = cache.get_json(cache_key)
    if cached is not None:
        cached["cache"] = "hit"
        return cached
    result = _retrieve_uncached(store, query, doc_type, top_k)
    cache.set_json(cache_key, result, ttl=600)
    result["cache"] = "miss"
    return result


def _retrieve_uncached(store: Store, query: str, doc_type: str, top_k: int = 5) -> dict[str, Any]:
    chunks = store.list_chunks(doc_type)  # 物理隔离：只取本库
    if not chunks:
        return {"chunks": [], "no_answer": True, "degraded": False, "top_vector": 0.0, "top_bm25": 0.0}
    cfg = get_embedding_config()
    q_tokens = tokenize(query)
    q_vec = embed_query(query)
    q_dim = len(q_vec)
    # 换了嵌入模型但没重建索引时，不同向量空间硬算 cosine 只会得到看似正常的错答案 → 直接报错
    for chunk in chunks:
        stored_model = chunk.get("embed_model") or ""
        stored_dim = int(chunk.get("embed_dim") or 0)
        vec = chunk.get("vector") or []
        if stored_model != cfg.model or stored_dim != q_dim or len(vec) != q_dim:
            raise EmbeddingMismatchError(
                f"知识库向量与当前嵌入模型不一致（库内：{stored_model or '未记录'} / {stored_dim or len(vec)} 维，"
                f"当前：{cfg.model} / {q_dim} 维）。请重新执行知识库入库："
                ".venv/Scripts/python -m app.rag.ingest"
            )
    bm25_rank = _bm25_rank(q_tokens, chunks)
    vec_rank = _vector_rank(q_vec, chunks)
    fused = rrf_fuse([vec_rank[:20], bm25_rank[:20]])
    by_id = {c["chunk_id"]: c for c in chunks}
    ranked_ids = sorted(fused.keys(), key=lambda cid: fused[cid], reverse=True)[:top_k]
    vec_scores = dict(vec_rank)
    bm25_scores = dict(bm25_rank)
    top_vector = max((s for _, s in vec_rank[:5]), default=0.0)
    top_bm25 = max((s for _, s in bm25_rank[:5]), default=0.0)
    no_answer = top_vector < MIN_VECTOR_SCORE and top_bm25 < MIN_BM25_SCORE
    # 词面覆盖率闸门：问题里的实词二元组至少要有一部分真的出现在命中的片段里，防止"沾边就答"
    q_grams = {t for t in q_tokens if len(t) >= 2}
    covered: set[str] = set()
    for cid in ranked_ids[:3]:
        covered.update(by_id[cid].get("tokens") or tokenize(by_id[cid]["content"]))
    coverage = (len(q_grams & covered) / len(q_grams)) if q_grams else 0.0
    if coverage < 0.25:
        no_answer = True
    results = []
    for cid in ranked_ids:
        c = dict(by_id[cid])
        c["rrf"] = fused[cid]
        c["vec_score"] = vec_scores.get(cid, 0.0)
        c["bm25_score"] = bm25_scores.get(cid, 0.0)
        c["tokens"] = c.get("tokens") or tokenize(c["content"])
        c.pop("vector", None)
        results.append(c)
    return {
        "chunks": results,
        "no_answer": no_answer,
        "degraded": False,
        "top_vector": round(top_vector, 4),
        "top_bm25": round(top_bm25, 4),
        "coverage": round(coverage, 3),
    }
