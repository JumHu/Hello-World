"""verify：身份核验（订单号 + 下单手机尾号四位），失败最多 3 次，通过后 10 分钟有效。"""
from __future__ import annotations

import time

from app.graph.state import ShopState
from app.infra.obs import log_event
from app.infra.phrasing import VERIFY_RETRY_TEXT
from app.infra.settings import get_settings
from app.infra.store import get_store


def _check_identity(order_id: str, last4: str, simulate_timeout: bool) -> bool:
    if simulate_timeout:
        raise TimeoutError("verify service timeout (simulated)")
    order = get_store().get_order(order_id)
    if not order:
        return False
    return str(order.get("phone_last4")) == str(last4)


def verify_node(state: ShopState) -> dict:
    settings = get_settings()
    slots = state.get("slots") or {}
    order_id = str(slots.get("order_id") or "").upper()
    last4 = str(slots.get("phone_last4") or "")
    verification = dict(state.get("verification") or {
        "status": "not_started", "attempts": 0, "verified_order_ids": [],
    })
    verified_ids = list(verification.get("verified_order_ids") or [])
    attempts = int(verification.get("attempts") or 0)
    if verification.get("current_order_id") != order_id:
        attempts = 0
    verified_ids = [x for x in verified_ids if isinstance(x, str)]
    simulate = state.get("simulate") or {}
    simulate_timeout = bool(simulate.get("verify_timeout")) or settings.simulate_verify_timeout

    ok = False
    timed_out = False
    for attempt in range(2):  # 核验服务超时/出错最多重试 1 次，不硬重试
        try:
            ok = _check_identity(order_id, last4, simulate_timeout)
            timed_out = False
            break
        except (TimeoutError, OSError) as exc:
            timed_out = True
            log_event("verify_error", level="warning", error=str(exc), attempt=attempt + 1)
            time.sleep(0.02)
    if timed_out:
        verification.update({
            "status": "timeout", "attempts": attempts, "verified_order_ids": verified_ids,
            "current_order_id": order_id,
        })
        log_event("verify_result", result="timeout", attempts=attempts)
        return {
            "verification": verification,
            "stage": "after_verify",
            "last_node": "verify",
            "active_flow": None,
            "degraded_flags": list(dict.fromkeys((state.get("degraded_flags") or []) + ["verify_timeout"])),
        }

    now = time.time()
    if ok:
        attempts += 1
        if order_id not in verified_ids:
            verified_ids.append(order_id)
        verification.update({
            "status": "passed", "attempts": attempts, "verified_order_ids": verified_ids,
            "verified_at": now, "expires_at": now + settings.verify_ttl_s, "current_order_id": order_id,
        })
        log_event("verify_result", result="passed", attempts=attempts)
        return {
            "verification": verification,
            "stage": "after_verify",
            "last_node": "verify",
            "active_flow": None,
        }

    attempts += 1
    verification.update({
        "status": "failed", "attempts": attempts, "verified_order_ids": verified_ids,
        "current_order_id": order_id,
    })
    log_event("verify_result", result="failed", attempts=attempts)
    updates = {
        "verification": verification,
        "stage": "after_verify",
        "last_node": "verify",
    }
    if attempts < 3:
        # 统一话术，不区分"订单不存在"还是"尾号错误"
        updates["reply_parts"] = [VERIFY_RETRY_TEXT]
        updates["active_flow"] = "awaiting_verify"
    else:
        updates["active_flow"] = None
    return updates
