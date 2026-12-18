"""API 业务封装：Runtime 持有图/存储/缓存；把图状态整理成脱敏的视图。"""
from __future__ import annotations

import time
from typing import Any

from app.graph.build import App, get_interrupt_payload
from app.infra.brain import check_llm_connection, llm_config_problem
from app.infra.cache import get_cache, reset_cache_singleton
from app.infra.obs import log_event, new_id
from app.infra.phrasing import pending_action_text
from app.infra.settings import get_settings, mask_dsn
from app.infra.store import reset_store_singleton
from app.rag.embedder import embedding_info

PENDING_FIELDS = (
    "action_id", "type", "order_id", "amount", "currency", "reason", "product_name",
    "rule_title", "rule_cite", "rule_excerpt", "explanation", "created_at", "expires_at",
)


class Runtime:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.app = App()
        self.store = self.app.store
        self.cache = get_cache()
        self.started_at = time.time()

    def close(self) -> None:
        try:
            self.app.close()
        finally:
            try:
                self.cache.close()
            except Exception:  # noqa: BLE001
                pass
            reset_cache_singleton()
            reset_store_singleton()


def mask_slots(slots: dict[str, Any]) -> dict[str, Any]:
    out = dict(slots or {})
    if "phone_last4" in out and out["phone_last4"]:
        out["phone_last4"] = "****"
    return out


def sanitize_pending(pending: dict[str, Any]) -> dict[str, Any]:
    view = {k: pending.get(k) for k in PENDING_FIELDS if pending.get(k) is not None}
    view.setdefault("amount", 0.0)
    view.setdefault("type", "refund")
    view.setdefault("order_id", "")
    try:
        view["amount"] = float(view["amount"])
    except (TypeError, ValueError):
        view["amount"] = 0.0
    return view


def build_trace(state: dict[str, Any] | None) -> dict[str, Any]:
    state = state or {}
    verification = state.get("verification") or {}
    intent = state.get("intent") or {}
    tools = state.get("tool_calls_log") or []
    return {
        "trace_id": state.get("trace_id") or "",
        "intent": {
            "primary": intent.get("primary"),
            "confidence": intent.get("confidence"),
            "sub_intents": intent.get("sub_intents") or [],
            "reason": intent.get("reason") or "",
        },
        "slots": mask_slots(state.get("slots") or {}),
        "citations": list(state.get("citations") or []),
        "tool_calls": tools[-12:],
        "tokens": int(state.get("tokens_used") or 0),
        "degraded_flags": list(state.get("degraded_flags") or []),
        "ticket_id": state.get("ticket_id"),
        "audit_id": state.get("audit_id"),
        "reason_code": state.get("reason_code"),
        "guard_triggered": bool(state.get("guard_triggered")),
        "verification": {
            "status": verification.get("status"),
            "attempts": verification.get("attempts"),
            "expires_at": verification.get("expires_at"),
        },
        "active_flow": state.get("active_flow"),
    }


def to_chat_response(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    payload = get_interrupt_payload(result)
    if payload and payload.get("type") == "approval_request":
        pending = payload.get("pending_action") or {}
        return {
            "thread_id": thread_id,
            "status": "pending_approval",
            "reply": pending_action_text(pending),
            "pending_action": sanitize_pending(pending),
            "trace": build_trace(result),
        }
    return {
        "thread_id": thread_id,
        "status": "answered",
        "reply": result.get("final_answer") or "",
        "pending_action": None,
        "trace": build_trace(result),
    }


def health_payload(runtime: Runtime) -> dict[str, Any]:
    db_ok, db_info, db_error = True, {}, None
    try:
        db_info = runtime.store.db_info()
    except Exception as exc:  # noqa: BLE001
        db_ok, db_error = False, f"{type(exc).__name__}: {exc}"
    cache_ok = runtime.cache.ping()
    llm_problem = llm_config_problem()
    llm_ok = not llm_problem
    emb = embedding_info()
    stored_meta: list[dict[str, Any]] = []
    try:
        stored_meta = runtime.store.kb_embedding_meta()
    except Exception as exc:  # noqa: BLE001 知识库为空/查询失败都体现在健康检查里
        log_event("health_kb_meta_error", level="warning", error=f"{type(exc).__name__}: {exc}")
    stored_models = sorted({m.get("embed_model") or "" for m in stored_meta})
    stored_dims = sorted({int(m.get("embed_dim") or 0) for m in stored_meta})
    emb_problem = emb.get("problem")
    consistent = False
    if not stored_meta:
        emb_problem = emb_problem or "知识库为空，请先执行入库：.venv/Scripts/python -m app.rag.ingest"
    elif emb.get("configured"):
        model_ok = stored_models == [emb.get("model")]
        dim_ok = (not emb.get("dim")) or stored_dims == [int(emb.get("dim") or 0)]
        consistent = model_ok and dim_ok
        if not consistent:
            emb_problem = (
                f"知识库向量由 {stored_models}（{stored_dims} 维）生成，当前嵌入模型为 "
                f"{emb.get('model')}（{emb.get('dim') or '?'} 维），请重新执行 python -m app.rag.ingest"
            )
    return {
        "status": "ok" if (db_ok and llm_ok and emb.get("configured") and consistent) else "degraded",
        "version": "1.0.0",
        "time": time.time(),
        "llm": {
            "configured": llm_ok,
            "model": runtime.settings.llm_model if llm_ok else "",
            "base_url": runtime.settings.llm_base_url if llm_ok else "",
            "problem": llm_problem or None,
        },
        "embedding": {
            "configured": bool(emb.get("configured")),
            "provider": emb.get("provider"),
            "model": emb.get("model"),
            "dim": int(emb.get("dim") or 0),
            "consistent": bool(consistent),
            "stored": stored_meta,
            "problem": emb_problem,
        },
        "database": {
            "ok": db_ok,
            "engine": "postgresql",
            "url": mask_dsn(runtime.store.database_url),
            "info": db_info,
            "error": db_error,
        },
        "cache": {"ok": cache_ok, "url": runtime.settings.redis_url, **runtime.cache.stats()},
        "uptime_s": round(time.time() - runtime.started_at, 1),
    }


def llm_check_payload() -> dict[str, Any]:
    """主动测试模型连通性（会产生一次极小 token 的模型调用）。"""
    return check_llm_connection()


def new_thread_id() -> str:
    return new_id("th")


def log_user_message(runtime: Runtime, thread_id: str, content: str) -> None:
    from app.guardrails.pii import mask_pii

    safe = str(content or "").replace("\x00", "")
    masked, _flags = mask_pii(safe)
    try:
        runtime.store.add_conversation(thread_id, "", "user", masked)
    except Exception as exc:  # noqa: BLE001
        log_event("conversation_log_failed", level="warning", error=str(exc), thread_id=thread_id)
