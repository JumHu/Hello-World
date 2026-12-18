"""Redis 缓存层：读走缓存、写失效靠命名空间版本号；Redis 不可用时自动降级为进程内 TTL 缓存，绝不阻塞业务。"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import redis

from app.infra.obs import log_event
from app.infra.settings import get_settings


def _hash_key(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


class Cache:
    def __init__(self, url: str | None = None, *, enabled: bool | None = None,
                 default_ttl: int | None = None, namespace: str | None = None,
                 record_metrics: bool = True) -> None:
        settings = get_settings()
        self.url = url if url is not None else settings.redis_url
        self.enabled = settings.cache_enabled if enabled is None else enabled
        self.default_ttl = default_ttl if default_ttl is not None else settings.cache_ttl_s
        self.namespace = namespace or settings.cache_namespace
        self.record_metrics = record_metrics
        self._client: redis.Redis | None = None
        self._degraded = False
        self._next_retry_at = 0.0
        self._local: dict[str, tuple[float, str]] = {}
        self._local_versions: dict[str, int] = {}
        self._hits = 0
        self._misses = 0
        self._local_hits = 0
        self._local_misses = 0
        self._lock = threading.Lock()

    # ---------- 连接与降级 ----------
    def _redis(self) -> redis.Redis | None:
        if not self.enabled:
            return None
        if self._client is not None:
            return self._client
        now = time.time()
        if now < self._next_retry_at:
            return None
        try:
            client = redis.Redis.from_url(
                self.url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.5,
                health_check_interval=30,
            )
            client.ping()
            self._client = client
            if self._degraded:
                log_event("cache_recovered", level="info")
            self._degraded = False
            return client
        except Exception as exc:  # noqa: BLE001
            self._mark_degraded(exc)
            return None

    def _mark_degraded(self, exc: Exception) -> None:
        self._client = None
        self._next_retry_at = time.time() + 15.0
        if not self._degraded:
            self._degraded = True
            log_event("cache_degraded", level="warning", error=f"{type(exc).__name__}: {exc}")
        else:
            self._degraded = True

    def _full_key(self, key: str) -> str:
        return f"{self.namespace}:{key}"

    # ---------- 统计 ----------
    def _record(self, name: str, local: bool = False) -> None:
        if name == "cache_hit":
            self._hits += 1
            if local:
                self._local_hits += 1
        else:
            self._misses += 1
            if local:
                self._local_misses += 1
        if not self.record_metrics:
            return
        try:
            from app.infra.store import get_store

            get_store().record_metric(name, 1.0, tags={"backend": self.backend})
        except Exception:  # noqa: BLE001 指标失败不影响业务
            pass

    # ---------- 基础读写 ----------
    def get_json(self, key: str) -> Any | None:
        full = self._full_key(key)
        client = self._redis()
        if client is not None:
            try:
                raw = client.get(full)
                if raw is None:
                    self._record("cache_miss")
                    return None
                self._record("cache_hit")
                return json.loads(raw)
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)
        value = self._local_get(full)
        if value is not None:
            self._record("cache_hit", local=True)
            return value
        self._record("cache_miss", local=True)
        return None

    def set_json(self, key: str, value: Any, ttl: int | None = None) -> None:
        if not self.enabled:
            return
        full = self._full_key(key)
        ttl_s = int(ttl if ttl is not None else self.default_ttl)
        client = self._redis()
        if client is not None:
            try:
                client.set(full, json.dumps(value, ensure_ascii=False), ex=max(1, ttl_s))
                return
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)
        self._local_set(full, value, ttl_s)

    def _local_get(self, full: str) -> Any | None:
        with self._lock:
            entry = self._local.get(full)
            if not entry:
                return None
            expires_at, payload = entry
            if expires_at < time.time():
                self._local.pop(full, None)
                return None
        try:
            return json.loads(payload)
        except Exception:  # noqa: BLE001
            return None

    def _local_set(self, full: str, value: Any, ttl_s: int) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        now = time.time()
        with self._lock:
            if len(self._local) > 2000:
                for k in [k for k, (exp, _) in self._local.items() if exp < now]:
                    self._local.pop(k, None)
                if len(self._local) > 2000:
                    self._local.clear()
            self._local[full] = (now + ttl_s, payload)

    # ---------- 命名空间版本（写失效） ----------
    def namespace_version(self, ns: str) -> str:
        key = f"{self.namespace}:ns:{ns}"
        client = self._redis()
        if client is not None:
            try:
                return str(client.get(key) or "0")
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)
        return str(self._local_versions.get(ns, 0))

    def bump_namespace(self, ns: str) -> None:
        key = f"{self.namespace}:ns:{ns}"
        client = self._redis()
        if client is not None:
            try:
                client.incr(key)
                return
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)
        self._local_versions[ns] = self._local_versions.get(ns, 0) + 1

    def delete_prefix(self, prefix: str) -> None:
        full_prefix = self._full_key(prefix)
        client = self._redis()
        if client is not None:
            try:
                keys = list(client.scan_iter(match=full_prefix + "*", count=200))
                if keys:
                    client.delete(*keys)
                return
            except Exception as exc:  # noqa: BLE001
                self._mark_degraded(exc)
        with self._lock:
            for k in [k for k in self._local if k.startswith(full_prefix)]:
                self._local.pop(k, None)

    # ---------- 状态 ----------
    @property
    def backend(self) -> str:
        if not self.enabled:
            return "disabled"
        return "redis" if self._client is not None and not self._degraded else "memory-fallback"

    def ping(self) -> bool:
        client = self._redis()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except Exception as exc:  # noqa: BLE001
            self._mark_degraded(exc)
            return False

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "hits": self._hits,
            "misses": self._misses,
            "local_hits": self._local_hits,
            "local_misses": self._local_misses,
            "degraded": bool(self._degraded),
        }

    def close(self) -> None:
        try:
            if self._client is not None:
                self._client.close()
        except Exception:  # noqa: BLE001
            pass
        self._client = None


_cache: Cache | None = None
_cache_lock = threading.Lock()


def get_cache() -> Cache:
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = Cache()
        return _cache


def reset_cache_singleton() -> None:
    global _cache
    with _cache_lock:
        if _cache is not None:
            _cache.close()
        _cache = None


__all__ = ["Cache", "get_cache", "reset_cache_singleton", "_hash_key"]
