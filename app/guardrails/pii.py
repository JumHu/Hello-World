"""PII 脱敏与手机尾号提取：明文手机号不进日志、不进 Prompt、不进评测集。"""
from __future__ import annotations

import hashlib
import re

PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ID_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
IP_RE = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
LAST4_RE = re.compile(r"尾号\s*[:：]?\s*(\d{4})")
PHONE_SALT = "shop-copilot-demo-salt"


def mask_pii(text: str) -> tuple[str, list[str]]:
    """把手机号/邮箱/证件号/IP 替换成脱敏标记，返回 (脱敏文本, 命中标记)。"""
    flags: list[str] = []

    def _phone(match: re.Match[str]) -> str:
        flags.append("phone")
        return f"[手机号:***{match.group(1)[-4:]}]"

    out = PHONE_RE.sub(_phone, text)
    if EMAIL_RE.search(out):
        flags.append("email")
        out = EMAIL_RE.sub("[邮箱已脱敏]", out)
    if ID_RE.search(out):
        flags.append("id")
        out = ID_RE.sub("[证件号已脱敏]", out)
    if IP_RE.search(out):
        flags.append("ip")
        out = IP_RE.sub("[IP已脱敏]", out)
    return out, flags


def extract_phone_last4(text: str) -> str | None:
    """从明文手机号、'尾号 3721' 或独立 4 位数字里提取下单手机尾号。"""
    match = PHONE_RE.search(text)
    if match:
        return match.group(1)[-4:]
    match = LAST4_RE.search(text)
    if match:
        return match.group(1)
    # 独立 4 位数字（不能是订单号/年份/价格的一部分）
    stripped = re.sub(r"[A-Za-z]\d{6,}", " ", text)
    stripped = re.sub(r"\d{5,}", " ", stripped)
    match = re.search(r"(?<![\d.])(\d{4})(?![\d.])", stripped)
    if match:
        return match.group(1)
    return None


def hash_phone_last4(last4: str) -> str:
    return hashlib.sha256(f"{PHONE_SALT}:{last4}".encode("utf-8")).hexdigest()


def contains_plain_phone(text: str) -> bool:
    return bool(PHONE_RE.search(text))
