"""建表并灌入全部合成数据（商品 / 订单 / 物流 / 知识库）。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.guardrails.pii import hash_phone_last4  # noqa: E402
from app.infra.store import Store, get_store  # noqa: E402
from app.rag.ingest import ingest_all  # noqa: E402

FIXTURES = ROOT / "data" / "fixtures"


def _load(name: str):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def seed_business(store: Store) -> dict[str, int]:
    now = time.time()
    store._exec("DELETE FROM products")
    store._exec("DELETE FROM orders")
    store._exec("DELETE FROM logistics")
    store._exec("DELETE FROM cart")
    store._exec("DELETE FROM refund_requests")
    products = _load("products.json")
    for p in products:
        store.upsert_product(p)
    orders = _load("orders.json")
    for o in orders:
        paid_at = now - float(o["paid_days_ago"]) * 86400
        delivered_days = o.get("delivered_days_ago")
        delivered_at = (now - float(delivered_days) * 86400) if delivered_days is not None else None
        pp_until = None
        if delivered_at is not None:
            pp_until = delivered_at + float(o.get("price_protection_days", 15)) * 86400
        store.insert_order({
            "order_id": o["order_id"], "sku": o["sku"], "qty": o["qty"], "paid_amount": o["paid_amount"],
            "paid_at": paid_at, "status": o["status"], "delivered_at": delivered_at,
            "phone_last4": o["phone_last4"], "phone_hash": hash_phone_last4(o["phone_last4"]),
            "price_protection_until": pp_until, "note": o.get("note", ""),
        })
    logistics = _load("logistics.json")
    for item in logistics:
        events = [
            {"at": now + float(ev["at_offset_days"]) * 86400, "text": ev["text"]}
            for ev in item.get("events", [])
        ]
        store.insert_logistics({
            "order_id": item["order_id"], "carrier": item.get("carrier", ""),
            "tracking_no": item.get("tracking_no", ""), "status": item.get("status", ""), "events": events,
        })
    return {"products": len(products), "orders": len(orders), "logistics": len(logistics)}


def seed_all(store: Store) -> dict[str, int]:
    result = seed_business(store)
    result.update(ingest_all(store))
    try:
        from app.infra.cache import get_cache

        cache = get_cache()
        cache.bump_namespace("catalog")  # 商品/订单数据变化后让旧工具缓存失效
        cache.bump_namespace("rag")
    except Exception:  # noqa: BLE001 缓存不可用不影响灌库
        pass
    return result


def ensure_seeded(store: Store) -> bool:
    """业务表或知识库为空时自动灌一次合成数据；返回是否执行了灌库。"""
    if store.count_products() == 0 or store.count_chunks() == 0:
        seed_all(store)
        return True
    return False


if __name__ == "__main__":
    store = get_store()
    stats = seed_all(store)
    print("seeded:", stats)
