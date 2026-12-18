"""Redis 缓存层测试：命中/未命中、命名空间失效、Redis 不可用自动降级内存、检索缓存接入。"""
from __future__ import annotations

from app.infra.cache import Cache, get_cache
from app.rag.retriever import retrieve


def test_cache_hit_miss_with_redis(app):
    cache = get_cache()
    cache.record_metrics = False
    assert cache.backend == "redis"
    assert cache.get_json("unit:miss-key") is None
    cache.set_json("unit:key", {"a": 1, "b": ["x"]}, ttl=60)
    assert cache.get_json("unit:key") == {"a": 1, "b": ["x"]}
    stats = cache.stats()
    assert stats["hits"] >= 1 and stats["misses"] >= 1


def test_cache_namespace_invalidation(app):
    cache = get_cache()
    cache.record_metrics = False
    v1 = cache.namespace_version("unitns")
    cache.set_json(f"unitns:{v1}:q", "old", ttl=60)
    assert cache.get_json(f"unitns:{v1}:q") == "old"
    cache.bump_namespace("unitns")
    v2 = cache.namespace_version("unitns")
    assert v2 != v1
    assert cache.get_json(f"unitns:{v2}:q") is None  # 旧版本 key 自然失效


def test_cache_fallback_when_redis_down(app):
    cache = Cache(url="redis://127.0.0.1:1/0", enabled=True, record_metrics=False)
    try:
        assert cache.get_json("down:miss") is None
        cache.set_json("down:key", {"ok": True}, ttl=60)
        assert cache.get_json("down:key") == {"ok": True}
        assert cache.backend == "memory-fallback"
        assert cache.stats()["degraded"] is True
        assert cache.ping() is False
    finally:
        cache.close()


def test_cache_disabled(app):
    cache = Cache(enabled=False, record_metrics=False)
    cache.set_json("off:key", 1)
    assert cache.get_json("off:key") is None
    assert cache.backend == "disabled"


def test_retrieve_uses_cache(app):
    cache = get_cache()
    cache.record_metrics = False
    r1 = retrieve(app.store, "拆封过的耳机还能七天无理由退货吗", "after_sale_policy", top_k=3)
    r2 = retrieve(app.store, "拆封过的耳机还能七天无理由退货吗", "after_sale_policy", top_k=3)
    assert r1["cache"] == "miss" and r2["cache"] == "hit"
    assert [c["chunk_id"] for c in r1["chunks"]] == [c["chunk_id"] for c in r2["chunks"]]
    assert r1["chunks"] and r1["no_answer"] is False
    # 不同 top_k 不互相命中
    r3 = retrieve(app.store, "拆封过的耳机还能七天无理由退货吗", "after_sale_policy", top_k=2)
    assert r3["cache"] == "miss" and len(r3["chunks"]) == 2
