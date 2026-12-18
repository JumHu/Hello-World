"""强约束槽位抽取：订单号 / 手机尾号 / 数量 / 预算等由代码从原文抽取并覆盖模型结果。

这不是对话规则引擎——意图识别、应答生成全部由大模型完成；这里只保证
「订单号、尾号、数量、金额」这类高风险字段不交给模型自由发挥。
"""
from __future__ import annotations

import re
from typing import Any

from app.guardrails.pii import LAST4_RE, PHONE_RE

USE_CASES = ["跑步", "运动", "通勤", "降噪", "音乐", "游戏", "游泳", "办公", "久戴", "睡眠", "通话"]
COLORS = ["黑色", "白色", "蓝色", "红色", "灰色", "透明", "米白", "粉色", "橙色"]

SLOT_KEYS = {"order_id", "phone_last4", "sku", "quantity", "reason", "budget", "use_case", "size"}


# 商品名里的通用品类词/修饰词：用户只说「耳机」「推荐耳机」时不能据此锁定某一款 SKU
_GENERIC_MATCH_TERMS = {
    "耳机", "蓝牙耳机", "无线蓝牙耳机", "运动蓝牙耳机", "降噪耳机", "耳夹耳机", "入耳耳机", "头戴耳机",
    "配件", "耳塞", "运动", "跑步", "通勤", "降噪", "音乐", "便宜", "快充", "穿戴", "无线", "蓝牙",
    "充电器", "充电头", "入门", "替换", "防水", "轻便", "智能", "无线充电",
}
_GENERIC_NAME_AFFIXES = ("智能", "运动", "无线", "蓝牙", "降噪", "耳夹", "入耳", "头戴", "三口", "快充", "硅胶", "耳机")


def _product_terms(name: str) -> set[str]:
    """从商品名提取有区分度的词：完整词、英文/数字型号片段、去掉通用前后缀后的名词。"""
    terms: set[str] = set()
    for tok in re.split(r"[\s,，。；;、/]+", name):
        tok = tok.strip()
        if len(tok) < 2:
            continue
        if tok not in _GENERIC_MATCH_TERMS:
            terms.add(tok.lower())
        for part in re.findall(r"[A-Za-z]{2,}\d*|\d+[A-Za-z]+", tok):
            if part.lower() not in _GENERIC_MATCH_TERMS:
                terms.add(part.lower())
        for affix in _GENERIC_NAME_AFFIXES:
            if tok.startswith(affix) and len(tok) - len(affix) >= 2:
                rest = tok[len(affix):]
                if rest not in _GENERIC_MATCH_TERMS:
                    terms.add(rest.lower())
            if tok.endswith(affix) and len(tok) - len(affix) >= 2:
                rest = tok[:-len(affix)]
                if rest not in _GENERIC_MATCH_TERMS:
                    terms.add(rest.lower())
    return terms


def match_product(text: str, products: list[dict[str, Any]]) -> str | None:
    """把用户原话定位到具体商品；只有明确指向且最高分唯一时才返回 SKU，泛词/多款同分不猜。"""
    lowered = text.lower()
    matches: list[tuple[int, int, int, str]] = []
    for idx, p in enumerate(products):
        score = 0
        positions: list[int] = []
        sku_l = p["sku"].lower()
        if sku_l in lowered:
            score += 100
            positions.append(lowered.index(sku_l))
        name = p["name"]
        if name.lower() in lowered:
            score += 80
            positions.append(lowered.index(name.lower()))
        for term in _product_terms(name):
            if term and term in lowered:
                score += 30
                positions.append(lowered.index(term))
        if score:
            matches.append((score, min(positions), idx, p["sku"]))
    matches.sort(key=lambda x: (-x[0], x[1], x[2]))
    if not matches or matches[0][0] < 30:
        return None
    return matches[0][3]


def extract_slots(text: str, products: list[dict[str, Any]]) -> dict[str, Any]:
    """代码抽取强约束槽位：订单号/尾号/数量这类强约束字段不交给模型自由发挥。"""
    slots: dict[str, Any] = {}
    match = re.search(r"(?<![A-Za-z0-9])[Aa](\d{8})(?!\d)", text)
    if match:
        slots["order_id"] = "A" + match.group(1)
    else:
        match = re.search(r"订单号\s*[:：]?\s*([A-Za-z0-9-]{6,20})", text)
        if match:
            slots["order_id"] = match.group(1).upper()

    if PHONE_RE.search(text):
        slots["phone_last4"] = PHONE_RE.search(text).group(1)[-4:]
    else:
        match = LAST4_RE.search(text)
        if match:
            slots["phone_last4"] = match.group(1)
        else:
            stripped = re.sub(r"[A-Za-z]\d{6,}", " ", text)
            stripped = re.sub(r"\d{5,}", " ", stripped)
            cands = re.findall(r"(?<![\d.])(\d{4})(?![\d.])", stripped)
            if len(cands) == 1 and slots.get("order_id") and not re.search(r"尾号", text):
                slots["phone_last4"] = cands[0]
            elif (len(cands) == 1 and len(text) <= 30
                  and not re.search(r"预算|以内|以下|元|块|价格|满\s*\d", text)):
                slots["phone_last4"] = cands[0]

    match = re.search(r"(?:预算\s*[:：]?\s*)?(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以内|以下|之内|内)", text)
    if not match:
        match = re.search(r"预算\s*[:：]?\s*(\d+(?:\.\d+)?)", text)
    if match:
        slots["budget"] = float(match.group(1))

    for case in USE_CASES:
        if case in text:
            slots["use_case"] = case
            break

    match = re.search(r"(\d+)\s*(?:个|件|副|只|盒|条|台|支)", text) or re.search(r"数量\s*[:：]?\s*(\d+)", text)
    if match:
        slots["quantity"] = int(match.group(1))

    color = re.search("(" + "|".join(COLORS) + ")", text)
    size_code = re.search(r"([SML])\s*码", text, re.I)
    if color or size_code:
        size = color.group(1) if color else ""
        if size_code:
            size = (size + " " if size else "") + size_code.group(1).upper() + "码"
        slots["size"] = size

    sku = match_product(text, products)
    if sku:
        slots["sku"] = sku
    return slots
