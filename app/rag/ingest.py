"""知识库入库：12 篇 Markdown（6 售前知识 + 6 售后规则），向量化后写入 PostgreSQL。

流程：先扫描并切块 → 用当前嵌入模型批量算向量 → 单事务替换 kb_docs/kb_chunks → bump Redis 检索缓存。
关键点：向量全部算完才动数据库；嵌入模型失败时旧知识库原样保留，不会出现半套数据。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from app.infra.settings import ROOT
from app.infra.store import Store
from app.rag.chunker import split_markdown, tokenize
from app.rag.embedder import EmbeddingError, embed_texts, embedding_info

KB_ROOT = ROOT / "data" / "kb"
DOC_TYPE_DIRS = {
    "buying_guide": "buying_guide",
    "after_sale_policy": "after_sale_policy",
}


def _collect(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    docs: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    seen_doc_ids: dict[str, str] = {}
    for doc_type, dirname in DOC_TYPE_DIRS.items():
        folder = root / dirname
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.md")):
            doc_id = path.stem
            if doc_id in seen_doc_ids:
                raise EmbeddingError(
                    f"文档名冲突：{path.relative_to(root)} 与 {seen_doc_ids[doc_id]} 同名（doc_id={doc_id}），"
                    "不同知识库目录下的文件名必须唯一"
                )
            seen_doc_ids[doc_id] = str(path.relative_to(root))
            text = path.read_text(encoding="utf-8")
            title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), doc_id)
            docs.append({"doc_id": doc_id, "doc_type": doc_type, "title": title,
                         "path": str(path.relative_to(root))})
            for chunk in split_markdown(doc_id, doc_type, text):
                chunks.append({
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_type": doc_type,
                    "heading": chunk.heading,
                    "content": chunk.content,
                    "tokens": tokenize(chunk.content),
                })
    return docs, chunks


def ingest_all(store: Store, kb_root: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    root = kb_root or KB_ROOT
    docs, chunks = _collect(root)
    if not chunks:
        raise EmbeddingError(
            f"知识库目录下没有可入库的 Markdown 文档（{root}），请确认处于 buying_guide / after_sale_policy 目录"
        )
    info = embedding_info()
    if not info.get("configured"):
        raise EmbeddingError(info.get("problem") or "嵌入模型未配置")
    # 先算完向量再动库：模型失败时旧知识库保持不变
    vectors = embed_texts([c["content"] for c in chunks], kind="passage")
    if len(vectors) != len(chunks):
        raise EmbeddingError("向量数量与切块数量不一致，入库中止")
    dim = len(vectors[0])
    model = info["model"]
    for chunk, vector in zip(chunks, vectors):
        chunk["vector"] = vector
        chunk["embed_model"] = model
        chunk["embed_dim"] = dim
    store.replace_kb(docs, chunks)
    try:
        from app.infra.cache import get_cache

        get_cache().bump_namespace("rag")  # 知识库更新后让旧检索缓存整体失效
    except Exception:  # noqa: BLE001 缓存不可用不影响入库
        pass
    return {
        "docs": len(docs),
        "chunks": len(chunks),
        "dim": dim,
        "provider": info["provider"],
        "model": model,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


if __name__ == "__main__":
    from app.infra.store import get_store

    try:
        result = ingest_all(get_store())
    except EmbeddingError as exc:
        print(f"[知识库入库失败] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        "知识库入库完成："
        f"{result['docs']} 篇 / {result['chunks']} 块 / {result['dim']} 维 / "
        f"provider={result['provider']} model={result['model']} / 耗时 {result['elapsed_ms']} ms"
    )
