"""结构化日志与 trace_id：每行一条 JSON 写 logs/app.jsonl，同时不打印任何凭据。"""
from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from app.infra.settings import get_settings

_trace_id: ContextVar[str] = ContextVar("trace_id", default="")
_thread_id: ContextVar[str] = ContextVar("thread_id", default="")
_lock = threading.Lock()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def set_trace(trace_id: str, thread_id: str = "") -> None:
    _trace_id.set(trace_id)
    if thread_id:
        _thread_id.set(thread_id)


def current_trace() -> str:
    return _trace_id.get() or ""


def current_thread() -> str:
    return _thread_id.get() or ""


def log_event(event: str, level: str = "info", **fields: Any) -> dict[str, Any]:
    settings = get_settings()
    record: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "level": level,
        "event": event,
        "trace_id": current_trace(),
        "thread_id": current_thread(),
    }
    for key, value in fields.items():
        if key in {"api_key", "token", "authorization", "password"}:
            continue
        record[key] = value
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock:
        with open(settings.logs_jsonl, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return record


@contextmanager
def span(node: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """一个 span 记录耗时；退出时写一条 JSON 日志。"""
    started = time.perf_counter()
    holder: dict[str, Any] = {}
    try:
        yield holder
    except Exception as exc:  # noqa: BLE001
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        log_event("span", level="error", node=node, ok=False, error_type=type(exc).__name__,
                  latency_ms=elapsed, **{**fields, **holder})
        raise
    else:
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        log_event("span", node=node, ok=True, latency_ms=elapsed, **{**fields, **holder})
