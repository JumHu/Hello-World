"""工具注册表：Pydantic 入参校验、分组授权、L0/L1/L2 权限分级、重试与降级。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from app.infra.obs import log_event, span
from app.infra.settings import get_settings
from app.infra.store import get_store
from app.rag.embedder import EmbeddingError


class ToolBusinessError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ToolPermissionError(Exception):
    pass


class ToolTransientError(Exception):
    pass


@dataclass
class ToolContext:
    thread_id: str = "th-default"
    trace_id: str = ""
    allowed_group: str = ""
    approval: dict[str, Any] | None = None
    simulate_failures: list[str] = field(default_factory=list)
    tool_calls_log: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolSpec:
    name: str
    group: str
    level: str  # L0 只读 / L1 可撤销 / L2 需人工确认
    description: str
    params_model: type[BaseModel]
    fn: Callable[..., dict[str, Any]]
    max_retries: int = 2


_REGISTRY: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> None:
    _REGISTRY[spec.name] = spec


def get_tool(name: str) -> ToolSpec | None:
    return _REGISTRY.get(name)


def list_tools(group: str | None = None) -> list[ToolSpec]:
    specs = list(_REGISTRY.values())
    if group:
        specs = [s for s in specs if s.group == group]
    return specs


def tool_schemas(group: str) -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "description": s.description,
            "parameters": s.params_model.model_json_schema(),
            "level": s.level,
        }
        for s in list_tools(group)
    ]


def _safe_args(args: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in (args or {}).items():
        if "phone" in key.lower():
            safe[key] = "***"
        elif isinstance(value, str) and len(value) > 80:
            safe[key] = value[:80] + "..."
        else:
            safe[key] = value
    return safe


def execute_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """统一工具入口：校验 → 授权 → 超时/重试 → 结构化结果。永不向外抛异常。"""
    settings = get_settings()
    spec = _REGISTRY.get(name)
    started = time.perf_counter()
    if not spec:
        return {"ok": False, "data": None, "error_code": "UNKNOWN_TOOL", "error": f"工具 {name} 不存在", "retryable": False}
    if ctx.allowed_group and spec.group != ctx.allowed_group:
        return _finish(name, started, {"ok": False, "data": None, "error_code": "PERMISSION_DENIED",
                                       "error": "该助手无权调用此工具", "retryable": False}, ctx, args)
    if spec.level == "L2":
        approval = ctx.approval or {}
        action_id = args.get("action_id")
        if not (approval.get("decision") in {"approved", "edited"} and approval.get("action_id") == action_id):
            return _finish(name, started, {"ok": False, "data": None, "error_code": "PERMISSION_DENIED",
                                           "error": "L2 工具需要有效的人工确认", "retryable": False}, ctx, args)
    try:
        validated = spec.params_model.model_validate(args)
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:3])
        return _finish(name, started, {"ok": False, "data": None, "error_code": "INVALID_ARGS",
                                       "error": f"参数校验失败：{detail}", "retryable": False}, ctx, args)

    attempts = 0
    last_error = ""
    while attempts <= spec.max_retries:
        attempts += 1
        try:
            if name in ctx.simulate_failures or settings.simulate_tool_failure == name:
                raise ToolTransientError("simulated transient failure")
            with span(f"tool.{name}", tool_name=name, attempt=attempts):
                data = spec.fn(validated, ctx, get_store())
            return _finish(name, started, {"ok": True, "data": data, "error_code": None, "error": None,
                                           "retryable": False, "attempts": attempts}, ctx, args)
        except ToolBusinessError as exc:
            return _finish(name, started, {"ok": False, "data": None, "error_code": exc.code,
                                           "error": exc.message, "retryable": False, "attempts": attempts}, ctx, args)
        except EmbeddingError:
            # 向量化配置错误不是工具临时故障：不能吞成 TOOL_UNAVAILABLE 转人工，交给 API 明确 503
            raise
        except ToolPermissionError as exc:
            return _finish(name, started, {"ok": False, "data": None, "error_code": "PERMISSION_DENIED",
                                           "error": str(exc), "retryable": False, "attempts": attempts}, ctx, args)
        except (ToolTransientError, TimeoutError, OSError) as exc:
            last_error = str(exc) or type(exc).__name__
            if attempts <= spec.max_retries:
                time.sleep(min(0.05 * (2 ** (attempts - 1)), 0.2))
                continue
        except Exception as exc:  # noqa: BLE001  工具内部异常同样转结构化失败
            last_error = f"{type(exc).__name__}: {exc}"
            break
    return _finish(name, started, {"ok": False, "data": None, "error_code": "TOOL_UNAVAILABLE",
                                   "error": f"工具暂不可用（{last_error}）", "retryable": True,
                                   "attempts": attempts}, ctx, args)


def _finish(name: str, started: float, result: dict[str, Any], ctx: ToolContext,
            args: dict[str, Any] | None = None) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    result["tool"] = name
    result["latency_ms"] = elapsed
    ctx.tool_calls_log.append({
        "tool": name, "args": _safe_args(args or {}), "ok": result["ok"],
        "error_code": result.get("error_code"), "ts": round(time.time(), 3),
        "attempts": result.get("attempts", 1),
    })
    log_event("tool_call", tool_name=name, tool_ok=result["ok"], error_code=result.get("error_code"),
              latency_ms=elapsed, level="info" if result["ok"] else "warning")
    try:
        get_store().record_metric("tool_call", 1.0 if result["ok"] else 0.0, ctx.trace_id, ctx.thread_id,
                                  {"tool": name, "ok": result["ok"]})
    except Exception:  # noqa: BLE001 指标失败不影响业务
        pass
    return result


def args_digest(args: dict[str, Any]) -> str:
    return json.dumps(_safe_args(args), ensure_ascii=False)[:240]
