"""嵌入模型层单测：哈希基线 / OpenAI 兼容接口（mock httpx）/ 本地 fastembed 模型 / 配置校验。"""
from __future__ import annotations

import json

import httpx
import pytest

from app.infra.settings import ROOT, reset_settings_cache
from app.rag.embedder import (
    HASH_DIM,
    HASH_MODEL,
    EmbeddingCallError,
    EmbeddingNotConfiguredError,
    cosine,
    embed_query,
    embed_texts,
    embedding_info,
    get_embedding_config,
    reset_embedding_state,
)


class _FakeResponse:
    def __init__(self, status_code: int, data: dict | None = None) -> None:
        self.status_code = status_code
        self._data = data or {}
        self.text = json.dumps(self._data, ensure_ascii=False)
        self.request = httpx.Request("POST", "https://embed.test/v1/embeddings")

    def json(self) -> dict:
        return self._data


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse], calls: list[dict]) -> None:
        self._responses = responses
        self._calls = calls

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *args) -> bool:
        return False

    def post(self, url: str, json: dict | None = None, headers: dict | None = None) -> _FakeResponse:
        self._calls.append({"url": url, "json": json, "headers": headers})
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]


def _patch_httpx(monkeypatch, responses: list[_FakeResponse]) -> list[dict]:
    calls: list[dict] = []
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: _FakeClient(responses, calls))
    return calls


def _embed_body(count: int, dim: int = 3, *, reverse: bool = False, base: float = 1.0) -> dict:
    items = [
        {"index": i, "embedding": [base + i + j * 0.1 for j in range(dim)], "object": "embedding"}
        for i in range(count)
    ]
    if reverse:
        items = list(reversed(items))
    return {"object": "list", "data": items, "usage": {"prompt_tokens": 5, "total_tokens": 5}}


@pytest.fixture
def hash_env(monkeypatch):
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("SHOP_EMBEDDING_MODEL", "")
    reset_settings_cache()
    reset_embedding_state()
    yield
    reset_settings_cache()
    reset_embedding_state()


@pytest.fixture
def remote_embed_env(monkeypatch):
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "openai_compatible")
    monkeypatch.setenv("SHOP_EMBEDDING_MODEL", "test-embed-model")
    monkeypatch.setenv("SHOP_EMBEDDING_BASE_URL", "https://embed.test/v1")
    monkeypatch.setenv("SHOP_EMBEDDING_API_KEY", "sk-embed-secret")
    monkeypatch.setenv("SHOP_EMBEDDING_QUERY_PREFIX", "")
    monkeypatch.setenv("SHOP_EMBEDDING_BATCH_SIZE", "2")
    monkeypatch.setenv("SHOP_EMBEDDING_MAX_RETRIES", "2")
    monkeypatch.setenv("SHOP_EMBEDDING_TIMEOUT_S", "5")
    reset_settings_cache()
    reset_embedding_state()
    yield
    reset_settings_cache()
    reset_embedding_state()


def test_hash_provider_is_deterministic_and_normalized(hash_env):
    vec1 = embed_query("拆封了还能退吗？运费谁出")
    vec2 = embed_query("拆封了还能退吗？运费谁出")
    assert len(vec1) == HASH_DIM and vec1 == vec2
    assert abs(sum(x * x for x in vec1) ** 0.5 - 1.0) < 1e-6
    assert cosine(vec1, vec2) == pytest.approx(1.0)
    info = embedding_info()
    assert info["provider"] == "hash" and info["model"] == HASH_MODEL and info["dim"] == HASH_DIM


def test_embed_texts_batch_and_cache(hash_env, monkeypatch):
    texts = ["跑步耳机怎么选", "拆封了还能退吗", "价保多久内可以补差价"]
    batch = embed_texts(texts)
    singles = [embed_texts([t])[0] for t in texts]
    assert batch == singles
    # 第二次请求命中内容寻址缓存，不再进入底层拼接函数
    import app.rag.embedder as embedder_mod

    def _boom(*_a, **_k):
        raise AssertionError("命中缓存后不应再计算哈希向量")

    monkeypatch.setattr(embedder_mod, "_hash_embed", _boom)
    assert embed_texts(texts) == batch


def test_unconfigured_local_model_returns_clear_problem(monkeypatch):
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("SHOP_EMBEDDING_MODEL", "")
    reset_settings_cache()
    reset_embedding_state()
    try:
        info = embedding_info()
        assert info["configured"] is False and "未配置嵌入模型" in info["problem"]
        with pytest.raises(EmbeddingNotConfiguredError):
            embed_query("拆封了还能退吗")
    finally:
        reset_settings_cache()
        reset_embedding_state()


def test_invalid_provider_rejected(monkeypatch):
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "bogus")
    reset_settings_cache()
    reset_embedding_state()
    try:
        with pytest.raises(EmbeddingNotConfiguredError):
            get_embedding_config()
    finally:
        reset_settings_cache()
        reset_embedding_state()


def test_openai_provider_batches_and_sorts_by_index(remote_embed_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [
        _FakeResponse(200, _embed_body(2, dim=3, reverse=True)),
        _FakeResponse(200, _embed_body(1, dim=3, base=9.0)),
    ])
    vectors = embed_texts(["第一段", "第二段", "第三段"])
    assert len(calls) == 2  # batch_size=2 → 3 条文本分 2 批
    assert calls[0]["url"] == "https://embed.test/v1/embeddings"
    assert calls[0]["json"]["model"] == "test-embed-model"
    assert calls[0]["json"]["input"] == ["第一段", "第二段"]
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-embed-secret"
    assert calls[1]["json"]["input"] == ["第三段"]
    assert len(vectors) == 3 and all(len(v) == 3 for v in vectors)
    # 即使服务端 data 乱序，也必须按 index 还原顺序
    assert vectors[0] == pytest.approx([1.0, 1.1, 1.2])
    assert vectors[1] == pytest.approx([2.0, 2.1, 2.2])
    assert vectors[2] == pytest.approx([9.0, 9.1, 9.2])
    assert embedding_info()["dim"] == 3


def test_openai_provider_query_prefix(remote_embed_env, monkeypatch):
    monkeypatch.setenv("SHOP_EMBEDDING_QUERY_PREFIX", "query: ")
    reset_settings_cache()
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, _embed_body(1, dim=2))])
    vector = embed_query("拆封了还能退吗")
    assert calls[0]["json"]["input"] == ["query: 拆封了还能退吗"]
    assert len(vector) == 2


def test_openai_provider_retries_5xx_then_succeeds(remote_embed_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [
        _FakeResponse(503, {"error": "busy"}),
        _FakeResponse(200, _embed_body(1, dim=4)),
    ])
    vectors = embed_texts(["重试测试"])
    assert len(calls) == 2
    assert len(vectors[0]) == 4


def test_openai_provider_4xx_no_retry_and_error_hides_key(remote_embed_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [_FakeResponse(404, {"error": {"code": "ModelNotOpen"}})])
    with pytest.raises(EmbeddingCallError) as excinfo:
        embed_texts(["模型未开通"])
    assert len(calls) == 1
    assert "HTTP 404" in str(excinfo.value)
    assert "sk-embed-secret" not in str(excinfo.value)


def test_openai_provider_retry_exhausted_raises(remote_embed_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [_FakeResponse(500, {"error": "down"})])
    with pytest.raises(EmbeddingCallError) as excinfo:
        embed_texts(["持续失败"])
    assert len(calls) == 3  # max_retries=2 → 首次 + 2 次重试
    assert "HTTP 500" in str(excinfo.value)


def test_openai_provider_rejects_count_and_dimension_anomaly(remote_embed_env, monkeypatch):
    _patch_httpx(monkeypatch, [_FakeResponse(200, _embed_body(1, dim=3))])
    with pytest.raises(EmbeddingCallError) as excinfo:
        embed_texts(["两条输入只返回一条一", "两条输入只返回一条二"])
    assert "格式异常" in str(excinfo.value)
    # 同一次返回不同维度
    bad = {"data": [
        {"index": 0, "embedding": [0.1, 0.2, 0.3]},
        {"index": 1, "embedding": [0.1, 0.2]},
    ]}
    _patch_httpx(monkeypatch, [_FakeResponse(200, bad)])
    with pytest.raises(EmbeddingCallError) as excinfo2:
        embed_texts(["向量维度不一致一", "向量维度不一致二"])
    assert "维度" in str(excinfo2.value)


def test_openai_provider_falls_back_to_llm_credentials(remote_embed_env, monkeypatch):
    monkeypatch.delenv("SHOP_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("SHOP_EMBEDDING_API_KEY", raising=False)
    monkeypatch.setenv("SHOP_LLM_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setenv("SHOP_LLM_API_KEY", "sk-gateway-secret")
    reset_settings_cache()
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, _embed_body(1, dim=2))])
    embed_texts(["沿用对话模型网关"])
    assert calls[0]["url"] == "https://gateway.test/v1/embeddings"
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-gateway-secret"


def test_local_provider_embeds_with_fastembed(monkeypatch):
    pytest.importorskip("fastembed")
    cache_dir = ROOT / ".models"
    if not cache_dir.exists() or not any(cache_dir.glob("**/*.onnx")):
        pytest.skip("本地模型尚未下载到 .models/（首次运行会联网下载，跳过离线单测）")
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("SHOP_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    monkeypatch.setenv("SHOP_EMBEDDING_CACHE_DIR", str(cache_dir))
    reset_settings_cache()
    reset_embedding_state()
    try:
        info = embedding_info()
        assert info["configured"] is True and info["dim"] == 512
        passage = embed_texts(["拆封查验不等于商品不完好，仍可按 7 天无理由申请退货。"])[0]
        query = embed_query("拆封了还能退吗？")
        assert len(passage) == 512 and len(query) == 512
        assert abs(sum(x * x for x in query) ** 0.5 - 1.0) < 1e-3
        assert cosine(query, passage) > 0.3
    finally:
        reset_settings_cache()
        reset_embedding_state()
