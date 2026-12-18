"""知识库向量化：可切换嵌入模型，向量与模型元数据一起写入 PostgreSQL。

provider：
- local：本地 ONNX 模型（默认 BAAI/bge-small-zh-v1.5，512 维，fastembed 加载），离线可用；
  首次使用需要下载模型到 .models/（约 90MB，可用 HF_ENDPOINT=https://hf-mirror.com 走镜像）。
- openai_compatible：调用 OpenAI 兼容的 POST {base_url}/embeddings（火山方舟 / OpenAI / 自建网关均可），
  模型名必须由 SHOP_EMBEDDING_MODEL 指定。
- hash：blake2b 特征哈希（384 维），零依赖确定性基线，仅用于单测与无模型环境的回归。

约束：
- 每个 chunk 的向量都带 embed_model / embed_dim；检索时若与当前配置不一致直接抛
  EmbeddingMismatchError，绝不拿不同模型/不同维度的向量硬算 cosine（会静默给出错误结果）。
- 外部调用有显式超时、429/5xx/网络错误重试（指数退避 + 抖动），4xx 不重试；失败直接抛错不降级。
"""
from __future__ import annotations

import hashlib
import math
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import httpx

from app.infra.obs import log_event
from app.infra.settings import ROOT, get_settings
from app.rag.chunker import tokenize

HASH_DIM = 384
HASH_MODEL = "blake2b-feature-hash-384"
VALID_PROVIDERS = {"local", "openai_compatible", "hash"}
_PROVIDER_ALIASES = {"openai": "openai_compatible", "api": "openai_compatible", "remote": "openai_compatible"}
_EMBED_CACHE_MAX = 8192


class EmbeddingError(RuntimeError):
    """向量化相关错误基类（API 层统一转 503，不静默降级）。"""


class EmbeddingNotConfiguredError(EmbeddingError):
    """嵌入模型未配置或配置无效。"""


class EmbeddingCallError(EmbeddingError):
    """嵌入模型调用失败（超时 / HTTP 错误 / 返回格式异常）。"""


class EmbeddingMismatchError(EmbeddingError):
    """知识库内向量与当前嵌入模型不一致，需要重新入库。"""


def _hash_embed(text: str) -> list[float]:
    """blake2b 特征哈希向量：确定性、零依赖，作为单测与无模型环境基线。"""
    vec = [0.0] * HASH_DIM
    for token in tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        idx = value % HASH_DIM
        sign = 1.0 if (value >> 8) & 1 else -1.0
        # 二元组/英文词权重高于单字，降低常见虚词干扰
        weight = 0.35 if len(token) == 1 else 1.0
        vec[idx] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str
    model: str
    base_url: str
    api_key: str
    query_prefix: str
    cache_dir: Path
    batch_size: int
    timeout_s: float
    max_retries: int


def get_embedding_config() -> EmbeddingConfig:
    s = get_settings()
    raw = (s.embedding_provider or "").strip().lower()
    provider = _PROVIDER_ALIASES.get(raw, raw)
    if provider not in VALID_PROVIDERS:
        raise EmbeddingNotConfiguredError(
            f"SHOP_EMBEDDING_PROVIDER={raw!r} 无效，可选：local / openai_compatible / hash"
        )
    if provider == "hash":
        return EmbeddingConfig("hash", HASH_MODEL, "", "", "", s.embedding_cache_dir, 16, 5.0, 0)
    model = (s.embedding_model or "").strip()
    if not model:
        raise EmbeddingNotConfiguredError(
            "未配置嵌入模型：请在 .env 设置 SHOP_EMBEDDING_MODEL"
            "（local 例：BAAI/bge-small-zh-v1.5；openai_compatible 填服务商模型名）"
        )
    base_url = (s.embedding_base_url or s.llm_base_url or "").strip().rstrip("/")
    api_key = (s.embedding_api_key or s.llm_api_key or "").strip()
    if provider == "openai_compatible":
        if not base_url:
            raise EmbeddingNotConfiguredError(
                "openai_compatible 嵌入模型缺少 SHOP_EMBEDDING_BASE_URL（或 SHOP_LLM_BASE_URL）"
            )
        if not api_key:
            raise EmbeddingNotConfiguredError(
                "openai_compatible 嵌入模型缺少 SHOP_EMBEDDING_API_KEY（或 SHOP_LLM_API_KEY）"
            )
    return EmbeddingConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        query_prefix=str(s.embedding_query_prefix or ""),
        cache_dir=s.embedding_cache_dir,
        batch_size=max(1, int(s.embedding_batch_size)),
        timeout_s=float(s.embedding_timeout_s),
        max_retries=max(0, int(s.embedding_max_retries)),
    )


# 进程内内容寻址缓存：同一文本（同 provider/model/kind）不重复调用模型；
# 评测集每条用例都会重建知识库，靠它避免重复 embed 32 个固定 chunk。
_EMBED_CACHE: "OrderedDict[str, tuple[float, ...]]" = OrderedDict()
_LOCAL_MODELS: dict[tuple[str, str], Any] = {}
_MEASURED_DIMS: dict[tuple[str, str], int] = {}
_LOCK = threading.RLock()


def reset_embedding_state() -> None:
    """清空进程内缓存与模型实例（单测切换 provider / 评测重置时调用）。"""
    with _LOCK:
        _EMBED_CACHE.clear()
        _LOCAL_MODELS.clear()
        _MEASURED_DIMS.clear()


def _local_model(cfg: EmbeddingConfig) -> Any:
    key = (cfg.model, str(cfg.cache_dir))
    with _LOCK:
        model = _LOCAL_MODELS.get(key)
        if model is not None:
            return model
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # 依赖缺失要给可执行修复命令
            raise EmbeddingNotConfiguredError(
                "缺少 fastembed 依赖：请执行 .venv/Scripts/python -m pip install fastembed==0.10.0"
            ) from exc
        try:
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)
            model = TextEmbedding(model_name=cfg.model, cache_dir=str(cfg.cache_dir))
        except Exception as exc:  # noqa: BLE001 模型不存在 / 下载失败 / onnxruntime 不可用
            raise EmbeddingCallError(
                f"本地嵌入模型 {cfg.model} 加载失败：{type(exc).__name__}: {exc}"
                "（首次使用需联网下载模型；国内可设置环境变量 HF_ENDPOINT=https://hf-mirror.com）"
            ) from exc
        _LOCAL_MODELS[key] = model
        return model


def _embed_local(cfg: EmbeddingConfig, texts: list[str], kind: str) -> list[list[float]]:
    model = _local_model(cfg)
    try:
        # query_embed 会按模型要求加检索指令前缀（如 BGE 中文的「为这个句子生成表示…」），
        # 文档侧用 embed(passage)；两边向量空间一致，query 侧用 query_embed 召回更稳。
        iterator = model.query_embed(texts) if kind == "query" else model.embed(texts, batch_size=cfg.batch_size)
        vectors = [[float(x) for x in vec] for vec in iterator]
    except Exception as exc:  # noqa: BLE001
        raise EmbeddingCallError(f"本地嵌入模型调用失败：{type(exc).__name__}: {exc}") from exc
    if len(vectors) != len(texts):
        raise EmbeddingCallError("本地嵌入模型返回的向量数量与输入不一致")
    return vectors


def _embed_remote(cfg: EmbeddingConfig, texts: list[str], kind: str) -> list[list[float]]:
    url = f"{cfg.base_url}/embeddings"
    headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
    out: list[list[float]] = []
    dim: int | None = None
    for start in range(0, len(texts), cfg.batch_size):
        batch = texts[start:start + cfg.batch_size]
        if kind == "query" and cfg.query_prefix:
            inputs = [cfg.query_prefix + t for t in batch]
        else:
            inputs = batch
        payload: dict[str, Any] = {"model": cfg.model, "input": inputs}
        data: dict[str, Any] | None = None
        last_error = ""
        attempt = 0
        for attempt in range(cfg.max_retries + 1):
            try:
                with httpx.Client(timeout=cfg.timeout_s) as client:
                    resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_error = f"HTTP {resp.status_code}"
                    raise httpx.HTTPStatusError(last_error, request=resp.request, response=resp)
                if resp.status_code >= 400:
                    # 4xx（除 429）不重试：模型没开通 / 模型名错 / key 错，重放只会浪费额度
                    raise EmbeddingCallError(
                        f"嵌入模型返回 HTTP {resp.status_code}"
                        "（请检查 SHOP_EMBEDDING_BASE_URL / SHOP_EMBEDDING_MODEL / SHOP_EMBEDDING_API_KEY）"
                    )
                data = resp.json()
                break
            except EmbeddingError:
                raise
            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.TransportError, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < cfg.max_retries:
                    delay = min(0.5 * (2 ** attempt) + random.uniform(0, 0.25), 3.0)
                    time.sleep(delay)
                    continue
                log_event("embedding_call_failed", level="error", provider=cfg.provider,
                          model=cfg.model, error=last_error)
                raise EmbeddingCallError(f"嵌入模型调用失败：{last_error}") from exc
        if not isinstance(data, dict):
            raise EmbeddingCallError("嵌入模型返回格式异常：响应不是 JSON 对象")
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(batch):
            raise EmbeddingCallError(
                f"嵌入模型返回格式异常：期望 {len(batch)} 条向量，"
                f"实际 {len(items) if isinstance(items, list) else '非列表'}"
            )
        try:
            items_sorted = sorted(items, key=lambda item: int(item.get("index", 0)))
        except (TypeError, ValueError, AttributeError) as exc:
            raise EmbeddingCallError("嵌入模型返回格式异常：data 条目缺少 index/embedding") from exc
        for item in items_sorted:
            vec = item.get("embedding") if isinstance(item, dict) else None
            if not isinstance(vec, list) or not vec:
                raise EmbeddingCallError("嵌入模型返回格式异常：存在空向量")
            try:
                floats = [float(x) for x in vec]
            except (TypeError, ValueError) as exc:
                raise EmbeddingCallError("嵌入模型返回格式异常：向量包含非数值") from exc
            if dim is None:
                dim = len(floats)
            elif len(floats) != dim:
                raise EmbeddingCallError("嵌入模型同一次返回的向量维度不一致")
            out.append(floats)
    return out


def embed_texts(texts: Iterable[str], *, kind: str = "passage") -> list[list[float]]:
    """批量向量化；kind=passage 用于知识库/文档，kind=query 用于检索问题。"""
    if kind not in {"passage", "query"}:
        raise ValueError("kind 只能是 passage 或 query")
    clean = [str(t or "") for t in texts]
    if not clean:
        return []
    cfg = get_embedding_config()
    prefix = f"{cfg.provider}|{cfg.model}|{kind}"
    keys = [f"{prefix}|{hashlib.sha256(t.encode('utf-8')).hexdigest()}" for t in clean]
    results: list[list[float] | None] = [None] * len(clean)
    missing_idx: list[int] = []
    missing_texts: list[str] = []
    with _LOCK:
        for i, (key, text) in enumerate(zip(keys, clean)):
            cached = _EMBED_CACHE.get(key)
            if cached is not None:
                _EMBED_CACHE.move_to_end(key)
                results[i] = list(cached)
            else:
                missing_idx.append(i)
                missing_texts.append(text)
    if missing_texts:
        started = time.perf_counter()
        if cfg.provider == "hash":
            vectors = [_hash_embed(t) for t in missing_texts]
        elif cfg.provider == "local":
            vectors = _embed_local(cfg, missing_texts, kind)
        else:
            vectors = _embed_remote(cfg, missing_texts, kind)
        dim = len(vectors[0]) if vectors else 0
        if len(vectors) != len(missing_texts) or dim == 0:
            raise EmbeddingCallError("嵌入结果数量或维度异常")
        for vec in vectors:
            if len(vec) != dim:
                raise EmbeddingCallError("嵌入模型返回了维度不一致的向量")
        with _LOCK:
            for i, text, vec in zip(missing_idx, missing_texts, vectors):
                key = keys[i]
                _EMBED_CACHE[key] = tuple(vec)
                _EMBED_CACHE.move_to_end(key)
                results[i] = vec
            while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
            _MEASURED_DIMS[(cfg.provider, cfg.model)] = dim
        log_event(
            "embedding_call",
            provider=cfg.provider,
            model=cfg.model,
            kind=kind,
            count=len(missing_texts),
            dim=dim,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    return [vec for vec in results if vec is not None]


def embed_query(text: str) -> list[float]:
    vectors = embed_texts([text], kind="query")
    if not vectors:
        raise EmbeddingCallError("查询向量化返回空结果")
    return vectors[0]


def embed(text: str) -> list[float]:
    """兼容旧调用：按文档侧向量化单条文本。"""
    vectors = embed_texts([text], kind="passage")
    if not vectors:
        raise EmbeddingCallError("文档向量化返回空结果")
    return vectors[0]


def _local_registry_dim(model_name: str) -> int:
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return 0
    try:
        for spec in TextEmbedding.list_supported_models():
            if spec.get("model") == model_name:
                return int(spec.get("dim") or 0)
    except Exception:  # noqa: BLE001 查不到维度不影响主流程，健康检查显示 0 即可
        return 0
    return 0


def embedding_info() -> dict[str, Any]:
    """给健康检查/启动提示用的当前向量化配置；不触发模型加载。"""
    s = get_settings()
    raw = (s.embedding_provider or "").strip().lower()
    try:
        cfg = get_embedding_config()
    except EmbeddingError as exc:
        return {
            "configured": False,
            "provider": _PROVIDER_ALIASES.get(raw, raw),
            "model": (s.embedding_model or "").strip(),
            "dim": 0,
            "problem": str(exc),
        }
    if cfg.provider == "hash":
        dim = HASH_DIM
    elif cfg.provider == "local":
        dim = _local_registry_dim(cfg.model) or _MEASURED_DIMS.get((cfg.provider, cfg.model), 0)
    else:
        dim = int(s.embedding_dim or 0) or _MEASURED_DIMS.get((cfg.provider, cfg.model), 0)
    return {
        "configured": True,
        "provider": cfg.provider,
        "model": cfg.model,
        "dim": dim,
        "problem": None,
    }


def embedding_signature() -> dict[str, Any]:
    """入库时写入知识库元数据的摘要。"""
    info = embedding_info()
    if not info.get("configured"):
        raise EmbeddingNotConfiguredError(info.get("problem") or "嵌入模型未配置")
    return {"provider": info["provider"], "model": info["model"], "dim": info["dim"]}


def default_cache_dir() -> Path:
    return ROOT / ".models"
