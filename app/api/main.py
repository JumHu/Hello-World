"""FastAPI 后端：REST 接口 + CORS（前端独立部署在 frontend/，通过 SHOP_API_BASE 指向本服务）。

启动：
    python devstack/dev_stack.py start
    uvicorn app.api.main:app --host 127.0.0.1 --port 8000
文档：http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import service
from app.infra.brain import LLMError, LLMNotConfiguredError, llm_configured
from app.infra.obs import log_event, new_id
from app.infra.settings import get_settings
from app.rag.embedder import EmbeddingError
from app.api.schemas import (
    ApprovalRequest,
    ChatRequest,
    ChatResponse,
    MessageView,
    OverviewResponse,
    SessionResponse,
    ThreadStateResponse,
    TraceView,
)
from app.infra.obs import log_event, new_id
from app.infra.settings import get_settings

API_VERSION = "1.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    runtime = service.Runtime()
    app.state.runtime = runtime
    log_event("api_started", version=API_VERSION, llm_model=runtime.settings.llm_model,
              llm_configured=llm_configured(),
              embedding_provider=runtime.settings.embedding_provider,
              embedding_model=runtime.settings.embedding_model)
    try:
        yield
    finally:
        runtime.close()


def get_runtime(request: Request) -> service.Runtime:
    return request.app.state.runtime


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="小店客服 Copilot API",
        version=API_VERSION,
        description=(
            "AI 小店客服 Copilot 后端：意图识别 → 护栏 → 核验 → 规则计算 → 人工确认（interrupt）→ 提交 → 审计。\n\n"
            "存储：PostgreSQL（业务数据 + LangGraph 存档）；缓存：Redis（检索结果 / 商品目录）。"
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Trace-Id", "X-Response-Time-Ms"],
    )

    @app.exception_handler(LLMNotConfiguredError)
    async def llm_not_configured_handler(request: Request, exc: LLMNotConfiguredError) -> JSONResponse:
        log_event("api_llm_not_configured", level="error", error=str(exc), path=request.url.path)
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
        log_event("api_llm_unavailable", level="error", error=str(exc), path=request.url.path)
        return JSONResponse(status_code=503, content={"detail": f"对话模型暂时不可用：{exc}"})

    @app.exception_handler(EmbeddingError)
    async def embedding_error_handler(request: Request, exc: EmbeddingError) -> JSONResponse:
        log_event("api_embedding_unavailable", level="error", error=f"{type(exc).__name__}: {exc}",
                  path=request.url.path)
        return JSONResponse(status_code=503, content={"detail": f"知识库向量化不可用：{exc}"})

    @app.middleware("http")
    async def trace_and_timing(request: Request, call_next):
        trace_id = request.headers.get("X-Trace-Id") or new_id("tr")
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 兜底：任何未捕获异常都返回统一 JSON
            log_event("api_unhandled_error", level="error", error=f"{type(exc).__name__}: {exc}",
                      path=request.url.path)
            response = JSONResponse(status_code=500, content={"detail": "服务内部错误，请稍后重试"})
        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    # ---------- 健康检查 ----------
    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        return service.health_payload(get_runtime(request))

    @app.post("/api/llm/check")
    def llm_check() -> dict[str, Any]:
        """主动测试对话模型连通性：返回 ok / model / latency_ms / error，不返回任何密钥。"""
        return service.llm_check_payload()

    # ---------- 会话 ----------
    @app.post("/api/sessions", response_model=SessionResponse)
    def create_session() -> dict[str, Any]:
        return {"thread_id": service.new_thread_id(), "created_at": time.time()}

    # ---------- 对话 ----------
    @app.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest, request: Request) -> dict[str, Any]:
        rt = get_runtime(request)
        thread_id = req.thread_id or service.new_thread_id()
        if rt.app.pending_interrupt(thread_id):
            raise HTTPException(status_code=409, detail="当前会话有待确认的申请单，请先处理审批（批准 / 改金额批准 / 拒绝）")
        service.log_user_message(rt, thread_id, req.message)
        try:
            result = rt.app.invoke(req.message, thread_id, user_id=req.user_id, simulate=req.simulate)
        except LLMNotConfiguredError as exc:
            log_event("api_chat_llm_not_configured", level="error", error=str(exc), thread_id=thread_id)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMError as exc:
            log_event("api_chat_llm_error", level="error", error=str(exc), thread_id=thread_id)
            raise HTTPException(status_code=503, detail=f"对话模型暂时不可用：{exc}") from exc
        except EmbeddingError as exc:
            log_event("api_chat_embedding_error", level="error", error=f"{type(exc).__name__}: {exc}",
                      thread_id=thread_id)
            raise HTTPException(status_code=503, detail=f"知识库向量化不可用：{exc}") from exc
        except Exception as exc:  # noqa: BLE001
            log_event("api_chat_error", level="error", error=f"{type(exc).__name__}: {exc}", thread_id=thread_id)
            raise HTTPException(status_code=500, detail=f"处理失败（{type(exc).__name__}），请稍后重试") from exc
        return service.to_chat_response(result, thread_id)

    # ---------- 人工确认 ----------
    @app.post("/api/approvals", response_model=ChatResponse)
    def submit_approval(req: ApprovalRequest, request: Request) -> dict[str, Any]:
        rt = get_runtime(request)
        if not rt.app.pending_interrupt(req.thread_id):
            raise HTTPException(status_code=409, detail="该会话当前没有待确认的申请单（可能已处理或已过期）")
        payload: dict[str, Any] = {
            "decision": req.decision,
            "by": req.by,
            "force_expired": req.force_expired,
        }
        if req.decision == "edited":
            payload["edited_params"] = req.edited_params
        try:
            result = rt.app.resume(req.thread_id, payload)
        except EmbeddingError as exc:
            log_event("api_approval_embedding_error", level="error", error=f"{type(exc).__name__}: {exc}",
                      thread_id=req.thread_id)
            raise HTTPException(status_code=503, detail=f"知识库向量化不可用：{exc}") from exc
        except Exception as exc:  # noqa: BLE001
            log_event("api_approval_error", level="error", error=f"{type(exc).__name__}: {exc}",
                      thread_id=req.thread_id)
            raise HTTPException(status_code=500, detail=f"审批恢复失败（{type(exc).__name__}）") from exc
        return service.to_chat_response(result, req.thread_id)

    # ---------- 会话状态 / 历史 ----------
    @app.get("/api/threads/{thread_id}", response_model=ThreadStateResponse)
    def thread_state(thread_id: str, request: Request) -> dict[str, Any]:
        rt = get_runtime(request)
        try:
            state = rt.app.get_state(thread_id)
            pending = rt.app.pending_interrupt(thread_id) if state else False
        except Exception:  # noqa: BLE001
            state, pending = {}, False
        messages = [
            MessageView(role=m["role"], content=m["content"], created_at=m["created_at"])
            for m in rt.store.get_conversation(thread_id)
        ]
        trace = TraceView(**service.build_trace(state)) if state else None
        pending_action = None
        if pending and state.get("pending_action"):
            pending_action = service.sanitize_pending(state.get("pending_action") or {})
        return {
            "thread_id": thread_id,
            "pending": pending,
            "pending_action": pending_action,
            "messages": messages,
            "cart": rt.store.list_cart(thread_id),
            "trace": trace,
        }

    @app.get("/api/threads/{thread_id}/messages", response_model=list[MessageView])
    def thread_messages(thread_id: str, request: Request) -> list[dict[str, Any]]:
        rt = get_runtime(request)
        return [
            {"role": m["role"], "content": m["content"], "created_at": m["created_at"]}
            for m in rt.store.get_conversation(thread_id)
        ]

    # ---------- 商品（演示用目录） ----------
    @app.get("/api/products")
    def products(request: Request) -> dict[str, Any]:
        rt = get_runtime(request)
        items = rt.store.list_products()
        return {"items": items, "count": len(items)}

    # ---------- 运营面板（演示环境只读；上线需加鉴权） ----------
    @app.get("/api/admin/overview", response_model=OverviewResponse)
    def admin_overview(request: Request) -> dict[str, Any]:
        rt = get_runtime(request)
        store = rt.store
        conv = store._one("SELECT COUNT(*) AS c FROM conversation_log") or {}
        return {
            "products": store.count_products(),
            "tickets": len(store.list_tickets()),
            "audit_logs": len(store.list_audit()),
            "refund_requests": len(store.list_refund_requests()),
            "conversations": int(conv.get("c") or 0),
            "cache": rt.cache.stats(),
            "metrics": store.metric_summary(),
        }

    @app.get("/api/admin/tickets")
    def admin_tickets(request: Request) -> dict[str, Any]:
        items = get_runtime(request).store.list_tickets()
        return {"items": items, "count": len(items)}

    @app.get("/api/admin/audit")
    def admin_audit(request: Request) -> dict[str, Any]:
        items = get_runtime(request).store.list_audit()
        return {"items": items, "count": len(items)}

    @app.get("/api/admin/refund-requests")
    def admin_refund_requests(request: Request) -> dict[str, Any]:
        items = get_runtime(request).store.list_refund_requests()
        return {"items": items, "count": len(items)}

    return app


app = create_app()
