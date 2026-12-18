"""主图装配：hub 式状态机（dispatch 读状态字段决定下一站）+ PostgreSQL checkpointer + interrupt 恢复。"""
from __future__ import annotations

from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.graph.nodes.approval import approval_node
from app.graph.nodes.as_prep import as_prep_node
from app.graph.nodes.clarify import clarify_node
from app.graph.nodes.decline import decline_node
from app.graph.nodes.exception_handling import exception_handling_node, handoff_node
from app.graph.nodes.execute import execute_node
from app.graph.nodes.intake import intake_node
from app.graph.nodes.intent import intent_node
from app.graph.nodes.kb_qa import kb_qa_node
from app.graph.nodes.logistics_query import logistics_query_node
from app.graph.nodes.presales import presales_node
from app.graph.nodes.refund_prepare import refund_prepare_node
from app.graph.nodes.refuse import refuse_node
from app.graph.nodes.respond import respond_node
from app.graph.nodes.task_splitter import task_splitter_node
from app.graph.nodes.verify import verify_node
from app.graph.routing import GuardError, decide
from app.graph.state import PROMPT_VERSION, ShopState
from app.infra.obs import new_id, set_trace
from app.infra.settings import get_settings, mask_dsn
from app.infra.store import get_store
from app.tools.aftersales_tools import register_all_tools

NODE_FUNCS = {
    "intake": intake_node,
    "intent_recognition": intent_node,
    "clarify": clarify_node,
    "task_splitter": task_splitter_node,
    "presales": presales_node,
    "kb_qa": kb_qa_node,
    "as_prep": as_prep_node,
    "verify": verify_node,
    "logistics_query": logistics_query_node,
    "refund_prepare": refund_prepare_node,
    "approval": approval_node,
    "execute": execute_node,
    "exception_handling": exception_handling_node,
    "handoff": handoff_node,
    "decline": decline_node,
    "refuse": refuse_node,
    "respond": respond_node,
}


def dispatch_node(state: ShopState) -> dict:
    """纯代码调度：查路由表/守卫，产出 next_step。路由表外一律落异常处理。"""
    try:
        next_step, updates = decide(state)
    except GuardError as exc:
        next_step = "exception_handling"
        updates = {
            "stage": "need_exception",
            "reason_code": "GUARD_BLOCKED",
            "guard_triggered": True,
            "error": {"reason_code": "GUARD_BLOCKED", "detail": f"{exc.check}: {exc.message}"},
            "alerts": list(state.get("alerts") or []) + [f"GUARD_BLOCKED: {exc.check}"],
        }
    except Exception as exc:  # noqa: BLE001 调度层任何异常都不允许"悄悄走下去"
        next_step = "exception_handling"
        updates = {
            "stage": "need_exception",
            "reason_code": "GUARD_BLOCKED",
            "guard_triggered": True,
            "error": {"reason_code": "GUARD_BLOCKED", "detail": f"dispatch error: {type(exc).__name__}: {exc}"},
            "alerts": list(state.get("alerts") or []) + ["GUARD_BLOCKED: dispatch_error"],
        }
    out = dict(updates or {})
    out["next_step"] = next_step
    out["last_node"] = "dispatch"
    return out


def route_after_dispatch(state: ShopState) -> str:
    nxt = state.get("next_step") or "__end__"
    if nxt == "__end__":
        return END
    if nxt not in NODE_FUNCS:
        return "exception_handling"
    return nxt


def build_graph(checkpointer: Any = None):
    register_all_tools()
    builder = StateGraph(ShopState)
    for name, fn in NODE_FUNCS.items():
        builder.add_node(name, fn)
    builder.add_node("dispatch", dispatch_node)
    builder.add_edge(START, "intake")
    for name in NODE_FUNCS:
        if name == "intake":
            builder.add_edge("intake", "dispatch")
        elif name == "respond":
            builder.add_edge("respond", END)
        else:
            builder.add_edge(name, "dispatch")
    builder.add_conditional_edges("dispatch", route_after_dispatch)
    return builder.compile(checkpointer=checkpointer)


class App:
    """对外唯一入口：invoke 一轮用户消息；resume 审批恢复；都基于同一个 PostgreSQL 存档。"""

    def __init__(self, auto_seed: bool = True) -> None:
        settings = get_settings()
        self.store = get_store()
        if auto_seed:
            from data.seed_db import ensure_seeded

            ensure_seeded(self.store)
        register_all_tools()
        try:
            self._ckpt_pool = ConnectionPool(
                self.store.database_url,
                min_size=1,
                max_size=max(2, settings.db_pool_max // 2),
                kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
                open=False,
                timeout=15,
            )
            self._ckpt_pool.open(wait=True, timeout=15)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"无法连接 PostgreSQL 存档库（{mask_dsn(self.store.database_url)}）：{exc}"
            ) from exc
        self.checkpointer = PostgresSaver(self._ckpt_pool)
        self.checkpointer.setup()
        self.graph = build_graph(self.checkpointer)

    def close(self) -> None:
        try:
            self._ckpt_pool.close()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

    def invoke(self, message: str, thread_id: str, user_id: str = "u_demo",
               simulate: dict[str, Any] | None = None, trace_id: str | None = None) -> dict:
        tid = trace_id or new_id("tr")
        set_trace(tid, thread_id)
        # PostgreSQL 文本/JSONB 不接受 NUL 字符；入库前先剔除（其余控制字符由 intake 校验判为乱码）
        safe_message = str(message if message is not None else "").replace("\x00", "")
        payload = {
            "raw_input": safe_message,
            "thread_id": thread_id,
            "user_id": user_id,
            "trace_id": tid,
            "simulate": simulate or {},
            "prompt_version": PROMPT_VERSION,
        }
        return self.graph.invoke(payload, self._config(thread_id))

    def resume(self, thread_id: str, response: dict[str, Any]) -> dict:
        set_trace(new_id("tr"), thread_id)
        return self.graph.invoke(Command(resume=response), self._config(thread_id))

    def get_state(self, thread_id: str) -> dict[str, Any]:
        snapshot = self.graph.get_state(self._config(thread_id))
        return dict(snapshot.values or {})

    def pending_interrupt(self, thread_id: str) -> bool:
        """该会话当前是否停在人工确认（interrupt）上。"""
        snapshot = self.graph.get_state(self._config(thread_id))
        interrupts = getattr(snapshot, "interrupts", None)
        if interrupts:
            return True
        for task in getattr(snapshot, "tasks", None) or ():
            if getattr(task, "interrupts", None):
                return True
        return False


def get_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", None)
    return value if isinstance(value, dict) else {"value": value}
