"""LangGraph State：所有节点读写同一份"病历本"，字段全部可 JSON 序列化。"""
from __future__ import annotations

from typing import Any, TypedDict

PROMPT_VERSION = "v1.0.0"


class ShopState(TypedDict, total=False):
    # 运行时注入
    thread_id: str
    trace_id: str
    user_id: str
    prompt_version: str
    # 本轮输入
    raw_input: str
    input_meta: dict[str, Any]
    simulate: dict[str, Any]
    sanitized_input: str
    pii_masked: bool
    injection_flags: list[str]
    fatal: str | None
    # 对话与意图
    messages: list[dict[str, str]]
    intent: dict[str, Any]
    slots: dict[str, Any]
    missing_slots: list[str]
    clarification_count: int
    clarification_candidates: list[str]
    # 任务队列（混合意图 ≤ 2 张子单）
    task_queue: list[dict[str, Any]]
    active_task: str | None
    as_prep_rounds: dict[str, int]
    active_flow: str | None
    # 核验与业务结果
    verification: dict[str, Any]
    product_result: dict[str, Any]
    kb_chunks: list[dict[str, Any]]
    citations: list[str]
    tool_calls_log: list[dict[str, Any]]
    # 预算计数
    steps: int
    tool_call_count: int
    tokens_used: int
    deadline_ts: float
    presales_rounds: int
    # 审批与执行
    pending_action: dict[str, Any] | None
    approval: dict[str, Any] | None
    action_result: dict[str, Any] | None
    audit_id: str | None
    # 异常与回复
    ticket_id: str | None
    reason_code: str | None
    guard_triggered: bool
    alerts: list[str]
    degraded_flags: list[str]
    reply_parts: list[str]
    final_answer: str
    error: dict[str, Any] | None
    priority: int
    # 控制流
    stage: str
    next_step: str
    last_node: str
