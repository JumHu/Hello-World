"""FastAPI 接口测试（TestClient 直连，真实 PostgreSQL + Redis 测试栈）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.infra.cache import get_cache, reset_cache_singleton
from app.infra.settings import reset_settings_cache
from app.infra.store import get_store, reset_store_singleton


@pytest.fixture
def client(isolated_env, fake_llm):
    store = get_store()
    store.reset_all()
    from data.seed_db import ensure_seeded

    ensure_seeded(store)
    cache = get_cache()
    cache.bump_namespace("rag")
    cache.bump_namespace("catalog")
    reset_cache_singleton()
    reset_store_singleton()

    from app.api.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["database"]["ok"] is True and data["database"]["engine"] == "postgresql"
    assert "postgres" in data["database"]["url"].lower() and "postgres:postgres" not in data["database"]["url"]
    assert data["cache"]["ok"] is True and data["cache"]["backend"] == "redis"
    assert data["llm"]["configured"] is True
    assert data["llm"]["model"] == "test-model" and data["llm"]["problem"] is None
    emb = data["embedding"]
    assert emb["configured"] is True and emb["consistent"] is True
    assert emb["provider"] == "hash" and emb["model"] == "blake2b-feature-hash-384"
    assert emb["dim"] == 384 and emb["problem"] is None
    assert emb["stored"] == [{"embed_model": "blake2b-feature-hash-384", "embed_dim": 384, "chunks": 32}]
    assert r.headers.get("x-trace-id")

    check = client.post("/api/llm/check")
    assert check.status_code == 200
    body = check.json()
    assert body["ok"] is True and body["configured"] is True and body["error"] is None
    assert body["model"] == "test-model"


def test_embedding_mismatch_returns_503_and_health_degraded(client):
    """库内向量模型与当前配置不一致：检索明确 503 并提示重新入库，健康检查标 degraded。"""
    get_store()._exec("UPDATE kb_chunks SET embed_model=%s WHERE doc_id=%s", ("other-embed-model", "asp_opened"))
    r = client.post("/api/chat", json={"message": "拆封了还能退吗？运费谁出"})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert "知识库向量化不可用" in detail and "ingest" in detail
    h = client.get("/api/health").json()
    assert h["status"] == "degraded"
    assert h["embedding"]["consistent"] is False
    assert "other-embed-model" in h["embedding"]["problem"]


def test_sessions_and_kb_chat(client):
    s = client.post("/api/sessions").json()
    assert s["thread_id"].startswith("th-")
    r = client.post("/api/chat", json={"message": "拆封了还能退吗？运费谁出", "thread_id": s["thread_id"]})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "answered"
    assert data["pending_action"] is None
    assert data["trace"]["intent"]["primary"] == "aftersale_policy_qa"
    assert data["trace"]["citations"] and all(c.startswith("asp_") for c in data["trace"]["citations"])
    assert "[" in data["reply"] or "退" in data["reply"]
    # 第二轮命中缓存（同一问题换会话）
    r2 = client.post("/api/chat", json={"message": "拆封了还能退吗？运费谁出"})
    assert r2.status_code == 200 and r2.json()["reply"] == data["reply"]
    assert client.get("/api/health").json()["cache"]["hits"] >= 1


def test_refund_flow_pending_conflict_and_approval(client, store):
    r = client.post("/api/chat", json={"message": "订单 A20261201 没声音了，申请退货退款，手机尾号 3721"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "pending_approval"
    assert data["pending_action"]["action_id"].startswith("ACT-")
    assert data["pending_action"]["amount"] == pytest.approx(499.0)
    assert data["pending_action"]["type"] == "refund"
    tid = data["thread_id"]

    # 待确认期间不能再发新消息
    r_conflict = client.post("/api/chat", json={"message": "在吗", "thread_id": tid})
    assert r_conflict.status_code == 409 and "待确认" in r_conflict.json()["detail"]

    # 待确认期间线程状态可恢复出申请单，但还没有任何退款/审计落库
    st = client.get(f"/api/threads/{tid}").json()
    assert st["pending"] is True and st["pending_action"]["amount"] == pytest.approx(499.0)
    assert store.list_refund_requests() == [] and store.list_audit() == []

    # 非法审批决定 / 缺少 edited_params → 422
    assert client.post("/api/approvals", json={"thread_id": tid, "decision": "maybe"}).status_code == 422
    assert client.post("/api/approvals", json={"thread_id": tid, "decision": "edited"}).status_code == 422

    # 改金额批准
    r_ok = client.post("/api/approvals", json={
        "thread_id": tid, "decision": "edited", "edited_params": {"amount": 300}, "by": "u_api",
    })
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["status"] == "answered" and "300.00" in body["reply"] and body["trace"]["audit_id"] == "A-000001"

    # 重复审批 → 409
    assert client.post("/api/approvals", json={"thread_id": tid, "decision": "approved"}).status_code == 409

    # 申请记录 / 审计 / 会话历史
    assert len(store.list_refund_requests()) == 1 and store.list_refund_requests()[0]["amount"] == pytest.approx(300.0)
    audit = store.list_audit()[0]
    assert audit["decision"] == "edited" and audit["original_params"]["amount"] == pytest.approx(499.0)
    hist = client.get(f"/api/threads/{tid}").json()
    assert hist["pending"] is False
    assert [m["role"] for m in hist["messages"]] == ["user", "assistant"]

    # 运营面板
    ov = client.get("/api/admin/overview").json()
    assert ov["refund_requests"] == 1 and ov["audit_logs"] == 1 and ov["conversations"] >= 2
    assert client.get("/api/admin/audit").json()["count"] == 1
    assert client.get("/api/admin/refund-requests").json()["items"][0]["order_id"] == "A20261201"


def test_approval_without_pending_returns_409(client):
    r = client.post("/api/approvals", json={"thread_id": "th-not-exist", "decision": "approved"})
    assert r.status_code == 409


def test_ticket_flow_and_admin_lists(client):
    msg = "我的订单 A20261205 发货了吗？手机尾号 2222"
    for _ in range(3):
        r = client.post("/api/chat", json={"message": msg, "thread_id": "th-api-ticket"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "answered"
    assert data["trace"]["reason_code"] == "VERIFY_FAILED" and data["trace"]["ticket_id"] == "T-000001"
    tickets = client.get("/api/admin/tickets").json()
    assert tickets["count"] == 1 and tickets["items"][0]["reason_code"] == "VERIFY_FAILED"


def test_input_validation_and_cors(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "啊" * 4001}).status_code == 422
    pre = client.options("/api/chat", headers={
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert pre.status_code in (200, 204)
    assert pre.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_llm_failure_and_unconfigured_return_503(client, monkeypatch, fake_llm):
    """没有离线规则引擎：模型调用失败或未配置时对话接口明确返回 503，不静默降级。"""
    from app.infra import brain

    def boom(*_a, **_k):
        raise brain.LLMUnavailableError("模拟模型故障")

    monkeypatch.setattr(brain, "chat_completion", boom)
    r = client.post("/api/chat", json={"message": "拆封了还能退吗？运费谁出"})
    assert r.status_code == 503 and "对话模型暂时不可用" in r.json()["detail"]
    assert "拆封" not in r.text

    monkeypatch.setattr(brain, "chat_completion", fake_llm)
    for name in ("SHOP_LLM_BASE_URL", "SHOP_LLM_API_KEY", "SHOP_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    reset_settings_cache()
    r2 = client.post("/api/chat", json={"message": "拆封了还能退吗？运费谁出"})
    assert r2.status_code == 503 and "未配置对话模型" in r2.json()["detail"]


def test_products_endpoint(client):
    data = client.get("/api/products").json()
    assert data["count"] == 12 and len(data["items"]) == 12
    assert all(p["price"] >= 0 for p in data["items"])
