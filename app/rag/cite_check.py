"""引用校验：引用的 chunk 必须存在、属于指定知识库、且与所在句有足够词面支撑。"""
from __future__ import annotations

import re
from typing import Any

from app.infra.store import Store

CITE_RE = re.compile(r"\[([A-Za-z0-9_]+#[a-z]\d+)\]")
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")


def check_citations(answer: str, doc_type: str, store: Store) -> dict[str, Any]:
    citations = CITE_RE.findall(answer)
    problems: list[str] = []
    if not citations:
        problems.append("no_citation")
    for cid in citations:
        chunk = store.get_chunk(cid)
        if not chunk:
            problems.append(f"missing_chunk:{cid}")
            continue
        if chunk.get("doc_type") != doc_type:
            problems.append(f"wrong_library:{cid}")
            continue
        chunk_tokens = set(chunk.get("tokens") or [])
        for sentence in _SENT_SPLIT.split(answer):
            if f"[{cid}]" not in sentence:
                continue
            clean = CITE_RE.sub("", sentence)
            content_chars = re.findall(r"[\u4e00-\u9fff]", clean)
            bigrams = {content_chars[i] + content_chars[i + 1] for i in range(len(content_chars) - 1)}
            if not bigrams:
                continue
            overlap = sum(1 for bg in bigrams if bg in chunk_tokens)
            if overlap < 2 and overlap / max(1, len(bigrams)) < 0.12:
                problems.append(f"unsupported:{cid}")
    return {"ok": not problems, "citations": citations, "problems": problems}
