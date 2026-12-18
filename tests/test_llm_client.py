"""远程 LLM 客户端测试（mock httpx，不发真实请求）：重试 / 4xx 不重试 / 推理模型空内容预算升级 / 连通性探测。"""
from __future__ import annotations

import json

import httpx
import pytest

from app.infra import brain
from app.infra.brain import LLMError, chat_completion, check_llm_connection, classify_intent
from app.infra.settings import reset_settings_cache


class _FakeResponse:
    def __init__(self, status_code: int, data: dict | None = None) -> None:
        self.status_code = status_code
        self._data = data or {}
        self.text = json.dumps(self._data, ensure_ascii=False)
        self.request = httpx.Request("POST", "https://llm.test/v1/chat/completions")

    def json(self) -> dict:
        return self._data


class _FakeClient:
    """按顺序返回预设响应；记录每次请求便于断言 URL / 负载 / 次数。"""

    def __init__(self, responses: list[_FakeResponse], calls: list[dict]) -> None:
        # 共享同一个响应列表：一次 chat_completion 的重试会新建 Client，需要按调用顺序消耗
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


@pytest.fixture
def remote_env(monkeypatch):
    monkeypatch.setenv("SHOP_LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("SHOP_LLM_API_KEY", "sk-test-secret-key")
    monkeypatch.setenv("SHOP_LLM_MODEL", "demo-reasoning-model")
    monkeypatch.setenv("SHOP_LLM_MAX_RETRIES", "2")
    monkeypatch.setenv("SHOP_LLM_TIMEOUT_S", "5")
    reset_settings_cache()
    yield
    reset_settings_cache()


def _patch_httpx(monkeypatch, responses: list[_FakeResponse]) -> list[dict]:
    calls: list[dict] = []
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: _FakeClient(responses, calls))
    return calls


def _ok_body(content: str, *, finish_reason: str = "stop", reasoning: str = "",
             prompt_tokens: int = 12, completion_tokens: int = 2) -> dict:
    return {
        "choices": [{
            "index": 0,
            "finish_reason": finish_reason,
            "message": {"role": "assistant", "content": content, "reasoning_content": reasoning},
        }],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def test_unconfigured_returns_clear_error(monkeypatch):
    for name in ("SHOP_LLM_BASE_URL", "SHOP_LLM_API_KEY", "SHOP_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    reset_settings_cache()
    try:
        info = check_llm_connection()
        assert info["configured"] is False and info["ok"] is False
        assert "未配置对话模型" in info["error"]
        assert "SHOP_LLM_API_KEY" in info["error"]
        assert "sk-" not in json.dumps(info)
        with pytest.raises(LLMError) as excinfo:
            chat_completion([{"role": "user", "content": "hi"}])
        assert "未配置对话模型" in str(excinfo.value)
    finally:
        reset_settings_cache()


def test_chat_completion_success_returns_finish_reason_and_usage(remote_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, _ok_body("OK", prompt_tokens=30, completion_tokens=4))])
    res = chat_completion([{"role": "user", "content": "hi"}], max_tokens=99, json_mode=True)
    assert res["content"] == "OK"
    assert res["tokens_in"] == 30 and res["tokens_out"] == 4
    assert res["finish_reason"] == "stop"
    assert res["model"] == "demo-reasoning-model"
    assert len(calls) == 1
    assert calls[0]["url"] == "https://llm.test/v1/chat/completions"
    assert calls[0]["json"]["max_tokens"] == 99
    assert calls[0]["json"]["response_format"] == {"type": "json_object"}
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-test-secret-key"


def test_reasoning_model_empty_content_escalates_max_tokens_and_succeeds(remote_env, monkeypatch):
    """推理模型把 max_tokens 全花在 reasoning 上导致 content 为空：自动放大预算重试并成功。"""
    empty = _ok_body("", finish_reason="length", reasoning="先分析一下……" * 20, prompt_tokens=10, completion_tokens=200)
    good = _ok_body("OK", finish_reason="stop", prompt_tokens=10, completion_tokens=5)
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, empty), _FakeResponse(200, good)])
    res = chat_completion([{"role": "user", "content": "你好"}], max_tokens=800)
    assert res["content"] == "OK"
    assert res["max_tokens"] == 3200
    assert res["tokens_in"] == 20 and res["tokens_out"] == 205  # 两次调用 token 合计
    assert [c["json"]["max_tokens"] for c in calls] == [800, 3200]


def test_reasoning_model_still_empty_after_escalation_raises(remote_env, monkeypatch):
    body = _ok_body("", finish_reason="length", reasoning="先分析一下用户意图……" * 20)
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, body)])
    with pytest.raises(LLMError) as excinfo:
        chat_completion([{"role": "user", "content": "hi"}], max_tokens=8)
    msg = str(excinfo.value)
    assert "空内容" in msg and "finish_reason=length" in msg and "max_tokens=128" in msg
    assert [c["json"]["max_tokens"] for c in calls] == [8, 32, 128]  # 最多放大 2 次


def test_classify_raises_when_model_content_empty(remote_env, monkeypatch):
    """无离线规则引擎：模型返回空内容时直接报错，不再降级到规则分类。"""
    body = _ok_body("", finish_reason="length", reasoning="思考被截断")
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, body)])
    with pytest.raises(LLMError) as excinfo:
        classify_intent("我的订单 A20261205 发货了吗？手机尾号 1948", [], {}, [])
    assert "空内容" in str(excinfo.value)
    # 800 → 3200 → 8192（封顶），仍为空则抛错
    assert [c["json"]["max_tokens"] for c in calls] == [800, 3200, 8192]


def test_retry_on_5xx_then_success(remote_env, monkeypatch):
    monkeypatch.setattr(brain.time, "sleep", lambda *_a, **_k: None)
    calls = _patch_httpx(monkeypatch, [
        _FakeResponse(503, {"error": "busy"}),
        _FakeResponse(200, _ok_body("OK")),
    ])
    res = chat_completion([{"role": "user", "content": "hi"}])
    assert res["content"] == "OK"
    assert len(calls) == 2


def test_4xx_is_not_retried(remote_env, monkeypatch):
    monkeypatch.setattr(brain.time, "sleep", lambda *_a, **_k: None)
    calls = _patch_httpx(monkeypatch, [_FakeResponse(401, {"error": "invalid api key"})])
    with pytest.raises(LLMError) as excinfo:
        chat_completion([{"role": "user", "content": "hi"}])
    assert "HTTP 401" in str(excinfo.value)
    assert len(calls) == 1


def test_retry_exhausted_raises(remote_env, monkeypatch):
    monkeypatch.setattr(brain.time, "sleep", lambda *_a, **_k: None)
    calls = _patch_httpx(monkeypatch, [_FakeResponse(502, {"error": "bad gateway"})])
    with pytest.raises(LLMError) as excinfo:
        chat_completion([{"role": "user", "content": "hi"}])
    assert "HTTPStatusError" in str(excinfo.value) or "502" in str(excinfo.value)
    assert len(calls) == 3  # 首次 + 重试 2 次


def test_check_llm_connection_ok_and_failure(remote_env, monkeypatch):
    calls = _patch_httpx(monkeypatch, [_FakeResponse(200, _ok_body("OK", prompt_tokens=9, completion_tokens=1))])
    info = check_llm_connection()
    assert info["ok"] is True and info["error"] is None
    assert info["configured"] is True and info["model"] == "demo-reasoning-model"
    assert info["tokens_in"] == 9 and info["tokens_out"] == 1
    assert "sk-test-secret-key" not in json.dumps(info)
    assert calls[0]["json"]["max_tokens"] == 256

    monkeypatch.setattr(brain.time, "sleep", lambda *_a, **_k: None)
    _patch_httpx(monkeypatch, [_FakeResponse(401, {"error": "unauthorized"})])
    bad = check_llm_connection()
    assert bad["ok"] is False and "HTTP 401" in bad["error"]
