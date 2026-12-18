"""API 请求/响应模型（Pydantic v2）。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class SessionResponse(BaseModel):
    thread_id: str
    created_at: float


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="顾客消息")
    thread_id: str | None = Field(default=None, max_length=64, description="会话 ID；不传则新建")
    user_id: str = Field(default="u_demo", max_length=64)
    simulate: dict[str, Any] = Field(default_factory=dict, description="演示用故障注入，如 {'verify_timeout': True}")


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=3, max_length=64)
    decision: Literal["approved", "edited", "rejected"]
    edited_params: dict[str, Any] | None = Field(default=None, description="改金额批准时的修订参数，仅允许 amount（只能改小）/reason")
    by: str = Field(default="u_demo", max_length=64)
    force_expired: bool = False

    @model_validator(mode="after")
    def _check_edited(self) -> "ApprovalRequest":
        if self.decision == "edited" and not self.edited_params:
            raise ValueError("decision=edited 时必须提供 edited_params")
        return self


class PendingActionView(BaseModel):
    action_id: str
    type: str
    order_id: str
    amount: float
    currency: str = "CNY"
    reason: str = ""
    product_name: str = ""
    rule_title: str = ""
    rule_cite: str = ""
    rule_excerpt: str = ""
    explanation: str = ""
    created_at: float = 0.0
    expires_at: float = 0.0


class TraceView(BaseModel):
    trace_id: str = ""
    intent: dict[str, Any] = Field(default_factory=dict)
    slots: dict[str, Any] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tokens: int = 0
    degraded_flags: list[str] = Field(default_factory=list)
    ticket_id: str | None = None
    audit_id: str | None = None
    reason_code: str | None = None
    guard_triggered: bool = False
    verification: dict[str, Any] = Field(default_factory=dict)
    active_flow: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    status: Literal["answered", "pending_approval"]
    reply: str
    pending_action: PendingActionView | None = None
    trace: TraceView


class MessageView(BaseModel):
    role: str
    content: str
    created_at: float


class ThreadStateResponse(BaseModel):
    thread_id: str
    pending: bool
    pending_action: PendingActionView | None = None
    messages: list[MessageView]
    cart: list[dict[str, Any]] = Field(default_factory=list)
    trace: TraceView | None = None


class OverviewResponse(BaseModel):
    products: int
    tickets: int
    audit_logs: int
    refund_requests: int
    conversations: int
    cache: dict[str, Any]
    metrics: dict[str, Any]
