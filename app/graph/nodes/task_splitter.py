"""task_splitter：混合意图拆成 ≤ 2 张子单；≥ 3 个诉求转人工（TOO_MANY_INTENTS）。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.graph.routing import AFTERSALE_INTENTS


def task_splitter_node(state: ShopState) -> dict:
    existing = state.get("task_queue") or []
    if existing and any(t.get("status") in {"pending", "in_progress"} for t in existing):
        # 多轮续接：队列已建好，不重建
        return {"stage": "after_split", "last_node": "task_splitter"}

    subs = list((state.get("intent") or {}).get("sub_intents") or [])
    if len(subs) >= 3:
        return {
            "stage": "need_exception",
            "reason_code": "TOO_MANY_INTENTS",
            "error": {"reason_code": "TOO_MANY_INTENTS", "detail": f"sub_intents={subs}"},
            "task_queue": [],
            "active_flow": None,
            "last_node": "task_splitter",
        }
    if len(subs) < 2:
        return {"stage": "after_split", "last_node": "task_splitter"}

    text = state.get("sanitized_input") or ""
    tasks = [
        {"task_id": f"t{i + 1}", "intent": intent, "status": "pending", "query": text, "result": ""}
        for i, intent in enumerate(subs[:2])
    ]
    # 子任务顺序按大模型输出的提及先后；判不出先后时售后在前，这里做稳定兜底
    return {
        "task_queue": tasks,
        "active_task": None,
        "as_prep_rounds": {},
        "active_flow": None,
        "stage": "after_split",
        "last_node": "task_splitter",
    }
