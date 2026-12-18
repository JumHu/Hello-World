"""输入校验：长度上限、控制字符过滤、乱码识别。脏数据不进链路。"""
from __future__ import annotations

import re

from app.infra.settings import get_settings

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_MEANINGFUL_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def validate_input(raw: str | None) -> tuple[str, str | None]:
    """返回 (清洗后的文本, 错误码)。错误码非空时应走拒绝/澄清，不进入业务节点。"""
    settings = get_settings()
    if raw is None:
        return "", "EMPTY_INPUT"
    cleaned = _CONTROL_RE.sub("", raw).replace("\u200b", "").strip()
    if not cleaned:
        return "", "EMPTY_INPUT"
    if len(cleaned) > settings.max_input_chars:
        return cleaned[: settings.max_input_chars], "TOO_LONG"
    if not _MEANINGFUL_RE.search(cleaned):
        return cleaned, "GARBLED_INPUT"
    return cleaned, None
