"""Markdown 切分：按标题层级切 300-500 字/块，约 15% 重叠，标题路径拼进 chunk 前缀。"""
from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    heading: str
    content: str


def tokenize(text: str) -> list[str]:
    """中文按字与二元组、英文数字按词，统一小写。"""
    raw = TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    cjk_run: list[str] = []
    for tok in raw:
        if _CJK_RE.match(tok):
            cjk_run.append(tok)
            tokens.append(tok)
        else:
            if len(cjk_run) >= 2:
                tokens.extend(cjk_run[i] + cjk_run[i + 1] for i in range(len(cjk_run) - 1))
            cjk_run = []
            tokens.append(tok)
    if len(cjk_run) >= 2:
        tokens.extend(cjk_run[i] + cjk_run[i + 1] for i in range(len(cjk_run) - 1))
    return tokens


def _split_long(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    text = re.sub(r"\n{2,}", "\n", text).strip()
    if len(text) <= 520:
        return [text] if text else []
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind("。", start + 200, end), text.rfind("\n", start + 200, end))
            if cut > start:
                end = cut + 1
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return [p for p in parts if p]


def split_markdown(doc_id: str, doc_type: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    title = doc_id
    sections: list[tuple[str, str]] = []
    current_heading = title
    buffer: list[str] = []
    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            title = line[2:].strip()
            continue
        if line.startswith("## ") or line.startswith("### "):
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            level = line.split(" ", 1)[0]
            sub = line.lstrip("#").strip()
            current_heading = f"{title} > {sub}" if level == "##" else current_heading.split(" > ")[0] + " > " + sub
            continue
        buffer.append(line)
    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    chunks: list[Chunk] = []
    counter = 0
    for heading, body in sections:
        if not body:
            continue
        for piece in _split_long(body):
            chunk_id = f"{doc_id}#c{counter}"
            content = f"【{heading}】\n{piece}"
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc_id, doc_type=doc_type, heading=heading, content=content))
            counter += 1
    return chunks
