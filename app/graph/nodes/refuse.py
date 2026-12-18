"""refuse：输入校验 fatal（空输入、超长、乱码）或套取系统提示词时直接拒绝。"""
from __future__ import annotations

from app.graph.state import ShopState
from app.infra.phrasing import REFUSE_TEXTS


def refuse_node(state: ShopState) -> dict:
    code = state.get("fatal") or "EMPTY_INPUT"
    return {
        "stage": "after_refuse",
        "last_node": "refuse",
        "reply_parts": [REFUSE_TEXTS.get(code, REFUSE_TEXTS["EMPTY_INPUT"])],
        "active_flow": None,
        "task_queue": [],
        "pending_action": None,
    }
