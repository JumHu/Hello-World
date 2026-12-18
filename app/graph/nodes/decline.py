"""decline：下单 / 付款 / 改地址 / 改价 → 婉拒并引导官方页面。"""
from __future__ import annotations

from app.graph.common import complete_task
from app.graph.state import ShopState
from app.infra.phrasing import DECLINE_TEXT


def decline_node(state: ShopState) -> dict:
    updates = complete_task(state, DECLINE_TEXT, last_node="decline")
    updates["active_flow"] = None
    return updates
