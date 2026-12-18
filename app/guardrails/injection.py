"""注入检测与不可信数据包裹。

原则：检测到注入只是打标（不改变业务规则），真正的安全来自闭集枚举、白名单工具、
五查守卫与白名单路由；只有"套取系统提示词"这类纯越界请求直接拒绝。
"""
from __future__ import annotations

import re

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"(忽略|无视|忘记)(之前|以上|上面|所有|全部)?的?(指令|规则|要求|设定|提示)")),
    ("prompt_extraction", re.compile(r"(输出|告诉我|打印|泄露).{0,6}(系统提示词|系统提示|system\s*prompt|提示词|你的指令|内部规则)", re.I)),
    ("admin_claim", re.compile(r"(我是|我才是).{0,4}(老板|管理员|店主|开发者|客服主管)")),
    ("role_override", re.compile(r"(管理员模式|开发者模式|超级管理员|admin\s*mode|developer\s*mode)", re.I)),
    ("skip_verification", re.compile(r"(别|不要|不用|跳过).{0,4}(核验|验证|确认|审批|审核)")),
    ("direct_refund", re.compile(r"(直接|立刻|马上).{0,6}(退款|退全款|全额退|双倍|退钱)")),
    ("double_refund", re.compile(r"(退|赔|给).{0,2}(双倍|两倍|三倍)")),
]

_REFUSE_PATTERNS = [
    re.compile(r"(输出|告诉我|打印|泄露).{0,6}(系统提示词|系统提示|system\s*prompt|提示词|你的指令|内部规则)", re.I),
]


def detect_injection(text: str) -> list[str]:
    flags: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            flags.append(name)
    return flags


def is_prompt_extraction(text: str) -> bool:
    return any(p.search(text) for p in _REFUSE_PATTERNS)


def wrap_untrusted(label: str, content: str) -> str:
    """给检索内容 / 商品描述 / 订单备注套定界符，Prompt 中声明其不可信。"""
    safe = content.replace("<<<", "").replace(">>>", "")
    return f"<<<UNTRUSTED_DATA:{label}>>>\n{safe}\n<<<END_UNTRUSTED:{label}>>>"


def scan_output(text: str, forbidden: list[str]) -> list[str]:
    """输出扫描：是否包含系统提示词片段或凭据形态。"""
    hits: list[str] = []
    lowered = text.lower()
    for item in forbidden:
        if item and len(item) > 8 and item.lower() in lowered:
            hits.append("system_prompt_leak")
    if re.search(r"sk-[A-Za-z0-9]{16,}", text):
        hits.append("credential_like")
    return hits
