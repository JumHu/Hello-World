"""PostgreSQL 存储层：业务表 + 工单 + 审计（仅追加触发器）+ 幂等 + 知识库索引 + 指标。

- 连接：psycopg3 ConnectionPool（dict_row），连接串来自 SHOP_DATABASE_URL；
- 结构化字段用 JSONB（psycopg 自动编解码）；
- audit_log 用数据库触发器保证只追加（UPDATE/DELETE 直接报错）。
"""
from __future__ import annotations

import threading
import time
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.infra.settings import get_settings, mask_dsn

SCHEMA_STATEMENTS: list[str] = [
    """CREATE TABLE IF NOT EXISTS products (
        sku TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT, price DOUBLE PRECISION, promo TEXT,
        stock_by_size JSONB, specs JSONB, tags JSONB, description TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY, sku TEXT, qty INTEGER, paid_amount DOUBLE PRECISION,
        paid_at DOUBLE PRECISION, status TEXT, delivered_at DOUBLE PRECISION,
        phone_last4 TEXT, phone_hash TEXT, price_protection_until DOUBLE PRECISION, note TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS logistics (
        id BIGSERIAL PRIMARY KEY, order_id TEXT, carrier TEXT, tracking_no TEXT,
        status TEXT, events JSONB
    )""",
    "CREATE INDEX IF NOT EXISTS idx_logistics_order ON logistics(order_id)",
    """CREATE TABLE IF NOT EXISTS cart (
        id BIGSERIAL PRIMARY KEY, thread_id TEXT, sku TEXT, qty INTEGER, created_at DOUBLE PRECISION
    )""",
    "CREATE INDEX IF NOT EXISTS idx_cart_thread ON cart(thread_id)",
    """CREATE TABLE IF NOT EXISTS refund_requests (
        id BIGSERIAL PRIMARY KEY, action_id TEXT, order_id TEXT, type TEXT,
        amount DOUBLE PRECISION, reason TEXT, status TEXT, audit_id TEXT, created_at DOUBLE PRECISION
    )""",
    """CREATE TABLE IF NOT EXISTS tickets (
        ticket_id TEXT PRIMARY KEY, thread_id TEXT, user_id TEXT, summary TEXT, intent JSONB,
        slots JSONB, verification JSONB, actions_taken JSONB, evidence JSONB, reason_code TEXT,
        priority INTEGER DEFAULT 0, created_at DOUBLE PRECISION
    )""",
    """CREATE TABLE IF NOT EXISTS audit_log (
        seq BIGSERIAL PRIMARY KEY, audit_id TEXT UNIQUE, thread_id TEXT, approver TEXT,
        created_at DOUBLE PRECISION, action_type TEXT, original_params JSONB,
        edited_params JSONB, decision TEXT, result JSONB
    )""",
    """CREATE OR REPLACE FUNCTION audit_log_append_only() RETURNS trigger AS $$
       BEGIN
         RAISE EXCEPTION 'audit_log is append-only';
       END;
       $$ LANGUAGE plpgsql""",
    "DROP TRIGGER IF EXISTS audit_no_update ON audit_log",
    """CREATE TRIGGER audit_no_update BEFORE UPDATE OR DELETE ON audit_log
       FOR EACH ROW EXECUTE FUNCTION audit_log_append_only()""",
    """CREATE TABLE IF NOT EXISTS idempotency (
        idem_key TEXT PRIMARY KEY, action_id TEXT, result JSONB, created_at DOUBLE PRECISION
    )""",
    """CREATE TABLE IF NOT EXISTS kb_docs (
        doc_id TEXT PRIMARY KEY, doc_type TEXT, title TEXT, path TEXT, updated_at DOUBLE PRECISION
    )""",
    """CREATE TABLE IF NOT EXISTS kb_chunks (
        chunk_id TEXT PRIMARY KEY, doc_id TEXT, doc_type TEXT, heading TEXT, content TEXT,
        tokens JSONB, vector JSONB, embed_model TEXT, embed_dim INTEGER, updated_at DOUBLE PRECISION
    )""",
    "CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc_type ON kb_chunks(doc_type)",
    # 兼容已存在的旧库：CREATE TABLE IF NOT EXISTS 不会补列
    "ALTER TABLE kb_chunks ADD COLUMN IF NOT EXISTS embed_model TEXT",
    "ALTER TABLE kb_chunks ADD COLUMN IF NOT EXISTS embed_dim INTEGER",
    """CREATE TABLE IF NOT EXISTS conversation_log (
        id BIGSERIAL PRIMARY KEY, thread_id TEXT, trace_id TEXT, role TEXT,
        content TEXT, created_at DOUBLE PRECISION
    )""",
    "CREATE INDEX IF NOT EXISTS idx_conversation_thread ON conversation_log(thread_id, id)",
    """CREATE TABLE IF NOT EXISTS metrics (
        id BIGSERIAL PRIMARY KEY, ts DOUBLE PRECISION, trace_id TEXT, thread_id TEXT,
        name TEXT, value DOUBLE PRECISION, tags JSONB
    )""",
    "CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)",
]

BUSINESS_TABLES = [
    "products", "orders", "logistics", "cart", "refund_requests", "tickets", "audit_log",
    "idempotency", "kb_docs", "kb_chunks", "conversation_log", "metrics", "counters",
]
CHECKPOINT_TABLES = ["checkpoints", "checkpoint_blobs", "checkpoint_writes"]


def now_ts() -> float:
    return time.time()


def _decode(row: dict[str, Any] | None, defaults: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """把 JSONB 列解成 Python 对象（兼容驱动已解码/未解码两种情况）。"""
    if row is None:
        return None
    out = dict(row)
    for key, default in (defaults or {}).items():
        value = out.get(key)
        if isinstance(value, str):
            import json

            try:
                value = json.loads(value)
            except Exception:  # noqa: BLE001
                value = default
        out[key] = default if value is None else value
    return out


class Store:
    def __init__(self, database_url: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        try:
            self.pool = ConnectionPool(
                self.database_url,
                min_size=settings.db_pool_min,
                max_size=settings.db_pool_max,
                kwargs={"row_factory": dict_row, "prepare_threshold": None},
                open=False,
                timeout=15,
            )
            self.pool.open(wait=True, timeout=15)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"无法连接 PostgreSQL（{mask_dsn(self.database_url)}）：{type(exc).__name__}: {exc}。"
                "请先启动本地开发栈：python devstack/dev_stack.py start"
            ) from exc
        self._setup_schema()

    def _setup_schema(self) -> None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                for sql in SCHEMA_STATEMENTS:
                    cur.execute(sql)

    # ---------- 基础设施 ----------
    def close(self) -> None:
        try:
            self.pool.close()
        except Exception:  # noqa: BLE001
            pass

    def db_info(self) -> dict[str, Any]:
        row = self._one("SELECT version() AS version, current_database() AS database")
        return {"database": (row or {}).get("database"), "version": (row or {}).get("version")}

    def reset_all(self) -> None:
        """清空全部业务数据（评测/单测隔离用；审计表仅此处允许整体清空）。"""
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                names = list(BUSINESS_TABLES)
                for table in CHECKPOINT_TABLES:
                    cur.execute("SELECT to_regclass(%s) AS reg", (f"public.{table}",))
                    if (cur.fetchone() or {}).get("reg"):
                        names.append(table)
                cur.execute("TRUNCATE TABLE " + ", ".join(names) + " RESTART IDENTITY")

    def _one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                row = cur.fetchone() if cur.description else None
        return dict(row) if row else None

    def next_id(self, name: str, prefix: str, width: int = 6) -> str:
        row = self._exec(
            "INSERT INTO counters(name, value) VALUES(%s, 1) "
            "ON CONFLICT (name) DO UPDATE SET value = counters.value + 1 RETURNING value",
            (name,),
        )
        value = int(row["value"])
        return f"{prefix}-{value:0{width}d}"

    # ---------- 商品 ----------
    def upsert_product(self, p: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO products(sku,name,category,price,promo,stock_by_size,specs,tags,description) "
            "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (sku) DO UPDATE SET name=EXCLUDED.name, category=EXCLUDED.category, "
            "price=EXCLUDED.price, promo=EXCLUDED.promo, stock_by_size=EXCLUDED.stock_by_size, "
            "specs=EXCLUDED.specs, tags=EXCLUDED.tags, description=EXCLUDED.description",
            (
                p["sku"], p["name"], p.get("category", ""), float(p["price"]), p.get("promo", "无"),
                Jsonb(p.get("stock_by_size", {})), Jsonb(p.get("specs", {})),
                Jsonb(p.get("tags", [])), p.get("description", ""),
            ),
        )

    @staticmethod
    def _decode_product(row: dict[str, Any]) -> dict[str, Any]:
        return _decode(row, {"stock_by_size": {}, "specs": {}, "tags": []}) or {}

    def get_product(self, sku: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM products WHERE sku=%s", (sku.upper(),))
        return self._decode_product(row) if row else None

    def list_products(self) -> list[dict[str, Any]]:
        return [self._decode_product(r) for r in self._all("SELECT * FROM products ORDER BY price ASC, sku ASC")]

    def count_products(self) -> int:
        row = self._one("SELECT COUNT(*) AS c FROM products")
        return int(row["c"]) if row else 0

    # ---------- 订单与物流 ----------
    def insert_order(self, o: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO orders(order_id,sku,qty,paid_amount,paid_at,status,delivered_at,"
            "phone_last4,phone_hash,price_protection_until,note) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (order_id) DO UPDATE SET sku=EXCLUDED.sku, qty=EXCLUDED.qty, "
            "paid_amount=EXCLUDED.paid_amount, paid_at=EXCLUDED.paid_at, status=EXCLUDED.status, "
            "delivered_at=EXCLUDED.delivered_at, phone_last4=EXCLUDED.phone_last4, "
            "phone_hash=EXCLUDED.phone_hash, price_protection_until=EXCLUDED.price_protection_until, "
            "note=EXCLUDED.note",
            (
                o["order_id"], o["sku"], int(o["qty"]), float(o["paid_amount"]), o["paid_at"], o["status"],
                o.get("delivered_at"), o.get("phone_last4"), o.get("phone_hash"),
                o.get("price_protection_until"), o.get("note", ""),
            ),
        )

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM orders WHERE order_id=%s", (order_id.upper(),))

    def list_orders(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM orders ORDER BY order_id")

    def find_orders_by_last4(self, last4: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM orders WHERE phone_last4=%s ORDER BY order_id", (last4,))

    def insert_logistics(self, l: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO logistics(order_id,carrier,tracking_no,status,events) VALUES(%s,%s,%s,%s,%s)",
            (l["order_id"], l.get("carrier", ""), l.get("tracking_no", ""), l.get("status", ""),
             Jsonb(l.get("events", []))),
        )

    def get_logistics(self, order_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM logistics WHERE order_id=%s ORDER BY id DESC LIMIT 1",
                        (order_id.upper(),))
        return _decode(row, {"events": []})

    # ---------- 购物车 ----------
    def add_cart_item(self, thread_id: str, sku: str, qty: int) -> dict[str, Any]:
        row = self._exec(
            "INSERT INTO cart(thread_id, sku, qty, created_at) VALUES(%s,%s,%s,%s) RETURNING id",
            (thread_id, sku.upper(), int(qty), now_ts()),
        )
        return {"cart_id": int(row["id"]), "thread_id": thread_id, "sku": sku.upper(), "qty": int(qty)}

    def list_cart(self, thread_id: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM cart WHERE thread_id=%s ORDER BY id", (thread_id,))

    # ---------- 退款申请 / 工单 / 审计 / 幂等 ----------
    def insert_refund_request(self, action_id: str, order_id: str, action_type: str, amount: float,
                              reason: str, status: str, audit_id: str | None = None) -> None:
        self._exec(
            "INSERT INTO refund_requests(action_id,order_id,type,amount,reason,status,audit_id,created_at) "
            "VALUES(%s,%s,%s,%s,%s,%s,%s,%s)",
            (action_id, order_id, action_type, float(amount), reason, status, audit_id, now_ts()),
        )

    def list_refund_requests(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM refund_requests ORDER BY id")

    def create_ticket(self, *, thread_id: str, user_id: str, summary: str, intent: dict[str, Any] | None,
                      slots: dict[str, Any], verification: dict[str, Any] | None,
                      actions_taken: list[Any], evidence: list[Any], reason_code: str,
                      priority: int = 0) -> str:
        ticket_id = self.next_id("ticket", "T", 6)
        self._exec(
            "INSERT INTO tickets(ticket_id,thread_id,user_id,summary,intent,slots,verification,"
            "actions_taken,evidence,reason_code,priority,created_at) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (ticket_id, thread_id, user_id, summary, Jsonb(intent or {}),
             Jsonb(slots or {}), Jsonb(verification or {}),
             Jsonb(actions_taken), Jsonb(evidence),
             reason_code, priority, now_ts()),
        )
        return ticket_id

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM tickets WHERE ticket_id=%s", (ticket_id,))
        return _decode(row, {"intent": {}, "slots": {}, "verification": {}, "actions_taken": [], "evidence": []})

    def list_tickets(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM tickets ORDER BY created_at DESC, ticket_id DESC")
        return [
            _decode(r, {"intent": {}, "slots": {}, "verification": {}, "actions_taken": [], "evidence": []}) or r
            for r in rows
        ]

    def append_audit(self, *, thread_id: str, approver: str, action_type: str,
                     original_params: dict[str, Any], edited_params: dict[str, Any] | None,
                     decision: str, result: dict[str, Any]) -> str:
        audit_id = self.next_id("audit", "A", 6)
        self._exec(
            "INSERT INTO audit_log(audit_id,thread_id,approver,created_at,action_type,original_params,"
            "edited_params,decision,result) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (audit_id, thread_id, approver, now_ts(), action_type,
             Jsonb(original_params), Jsonb(edited_params) if edited_params is not None else Jsonb(None),
             decision, Jsonb(result)),
        )
        return audit_id

    def list_audit(self) -> list[dict[str, Any]]:
        rows = self._all("SELECT * FROM audit_log ORDER BY seq")
        return [_decode(r, {"original_params": {}, "edited_params": None, "result": {}}) or r for r in rows]

    def get_idempotency(self, idem_key: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM idempotency WHERE idem_key=%s", (idem_key,))
        return _decode(row, {"result": {}})

    def save_idempotency(self, idem_key: str, action_id: str, result: dict[str, Any]) -> None:
        self._exec(
            "INSERT INTO idempotency(idem_key, action_id, result, created_at) VALUES(%s,%s,%s,%s) "
            "ON CONFLICT (idem_key) DO NOTHING",
            (idem_key, action_id, Jsonb(result), now_ts()),
        )

    # ---------- 知识库 ----------
    def clear_kb(self) -> None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM kb_chunks")
                cur.execute("DELETE FROM kb_docs")

    def insert_kb_doc(self, doc_id: str, doc_type: str, title: str, path: str) -> None:
        self._exec(
            "INSERT INTO kb_docs(doc_id,doc_type,title,path,updated_at) VALUES(%s,%s,%s,%s,%s) "
            "ON CONFLICT (doc_id) DO UPDATE SET doc_type=EXCLUDED.doc_type, title=EXCLUDED.title, "
            "path=EXCLUDED.path, updated_at=EXCLUDED.updated_at",
            (doc_id, doc_type, title, path, now_ts()),
        )

    def insert_kb_chunk(self, chunk_id: str, doc_id: str, doc_type: str, heading: str,
                        content: str, tokens: list[str], vector: list[float],
                        embed_model: str = "", embed_dim: int = 0) -> None:
        self._exec(
            "INSERT INTO kb_chunks(chunk_id,doc_id,doc_type,heading,content,tokens,vector,"
            "embed_model,embed_dim,updated_at) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (chunk_id) DO UPDATE SET doc_id=EXCLUDED.doc_id, doc_type=EXCLUDED.doc_type, "
            "heading=EXCLUDED.heading, content=EXCLUDED.content, tokens=EXCLUDED.tokens, "
            "vector=EXCLUDED.vector, embed_model=EXCLUDED.embed_model, embed_dim=EXCLUDED.embed_dim, "
            "updated_at=EXCLUDED.updated_at",
            (chunk_id, doc_id, doc_type, heading, content, Jsonb(tokens), Jsonb(vector),
             embed_model, int(embed_dim or 0), now_ts()),
        )

    def replace_kb(self, docs: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> None:
        """单事务全量替换知识库：中途失败整体回滚，不会出现半套旧块 + 半套新块。"""
        ts = now_ts()
        with self.pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM kb_chunks")
                    cur.execute("DELETE FROM kb_docs")
                    for doc in docs:
                        cur.execute(
                            "INSERT INTO kb_docs(doc_id,doc_type,title,path,updated_at) "
                            "VALUES(%s,%s,%s,%s,%s)",
                            (doc["doc_id"], doc["doc_type"], doc["title"], doc["path"], ts),
                        )
                    for chunk in chunks:
                        cur.execute(
                            "INSERT INTO kb_chunks(chunk_id,doc_id,doc_type,heading,content,tokens,"
                            "vector,embed_model,embed_dim,updated_at) "
                            "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (
                                chunk["chunk_id"], chunk["doc_id"], chunk["doc_type"], chunk["heading"],
                                chunk["content"], Jsonb(chunk["tokens"]), Jsonb(chunk["vector"]),
                                chunk["embed_model"], int(chunk["embed_dim"]), ts,
                            ),
                        )

    def kb_embedding_meta(self) -> list[dict[str, Any]]:
        """库内向量按嵌入模型/维度分组统计，用于健康检查发现「换了模型没重新入库」。"""
        rows = self._all(
            "SELECT COALESCE(embed_model,'') AS embed_model, COALESCE(embed_dim,0) AS embed_dim, "
            "COUNT(*) AS chunks FROM kb_chunks GROUP BY COALESCE(embed_model,''), COALESCE(embed_dim,0) "
            "ORDER BY embed_model, embed_dim"
        )
        return [
            {"embed_model": r["embed_model"], "embed_dim": int(r["embed_dim"] or 0), "chunks": int(r["chunks"])}
            for r in rows
        ]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM kb_chunks WHERE chunk_id=%s", (chunk_id,))
        return _decode(row, {"tokens": [], "vector": []})

    def list_chunks(self, doc_type: str | None = None) -> list[dict[str, Any]]:
        if doc_type:
            rows = self._all("SELECT * FROM kb_chunks WHERE doc_type=%s ORDER BY chunk_id", (doc_type,))
        else:
            rows = self._all("SELECT * FROM kb_chunks ORDER BY chunk_id")
        return [_decode(r, {"tokens": [], "vector": []}) or r for r in rows]

    def count_chunks(self) -> int:
        row = self._one("SELECT COUNT(*) AS c FROM kb_chunks")
        return int(row["c"]) if row else 0

    # ---------- 会话记录 / 指标 ----------
    def add_conversation(self, thread_id: str, trace_id: str, role: str, content: str) -> None:
        self._exec(
            "INSERT INTO conversation_log(thread_id,trace_id,role,content,created_at) VALUES(%s,%s,%s,%s,%s)",
            (thread_id, trace_id, role, content, now_ts()),
        )

    def get_conversation(self, thread_id: str, limit: int = 200) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT * FROM conversation_log WHERE thread_id=%s ORDER BY id DESC LIMIT %s", (thread_id, limit)
        )
        return list(reversed(rows))

    def record_metric(self, name: str, value: float, trace_id: str = "", thread_id: str = "",
                      tags: dict[str, Any] | None = None) -> None:
        self._exec(
            "INSERT INTO metrics(ts,trace_id,thread_id,name,value,tags) VALUES(%s,%s,%s,%s,%s,%s)",
            (now_ts(), trace_id, thread_id, name, float(value), Jsonb(tags or {})),
        )

    def list_metrics(self, since_ts: float | None = None) -> list[dict[str, Any]]:
        if since_ts is None:
            rows = self._all("SELECT * FROM metrics ORDER BY id")
        else:
            rows = self._all("SELECT * FROM metrics WHERE ts>=%s ORDER BY id", (since_ts,))
        return [_decode(r, {"tags": {}}) or r for r in rows]

    def metric_summary(self, since_ts: float | None = None) -> dict[str, Any]:
        rows = self._all(
            "SELECT name, COUNT(*) AS count, COALESCE(SUM(value), 0) AS total FROM metrics "
            + ("WHERE ts>=%s " if since_ts is not None else "")
            + "GROUP BY name ORDER BY name",
            (since_ts,) if since_ts is not None else (),
        )
        return {r["name"]: {"count": int(r["count"]), "total": float(r["total"])} for r in rows}


_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _store
    with _store_lock:
        if _store is None:
            _store = Store()
        return _store


def reset_store_singleton() -> None:
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = None
