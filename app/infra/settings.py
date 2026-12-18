"""集中读取配置：凭据只从环境变量来，代码与日志里不出现明文 key。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
# 自动加载项目根目录 .env（不存在则忽略）；override=False：命令行或部署平台已注入的变量优先
load_dotenv(ROOT / ".env", override=False)

DEFAULT_DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:5432/postgres"
DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str) -> tuple[str, ...]:
    raw = os.getenv(name, default)
    return tuple(x.strip() for x in raw.split(",") if x.strip())


@dataclass(frozen=True)
class Settings:
    database_url: str
    db_pool_min: int
    db_pool_max: int
    redis_url: str
    cache_enabled: bool
    cache_ttl_s: int
    cache_namespace: str
    cors_origins: tuple[str, ...]
    log_dir: Path
    logs_jsonl: Path
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_s: float
    llm_max_retries: int
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    embedding_query_prefix: str
    embedding_dim: int
    embedding_cache_dir: Path
    embedding_batch_size: int
    embedding_timeout_s: float
    embedding_max_retries: int
    input_price_per_1k: float
    output_price_per_1k: float
    verify_ttl_s: float
    approval_ttl_s: float
    task_wall_clock_s: float
    presales_wall_clock_s: float
    token_budget: int
    token_budget_mixed: int
    max_input_chars: int
    intent_confidence_threshold: float
    simulate_verify_timeout: bool
    simulate_tool_failure: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    log_dir = Path(os.getenv("SHOP_LOG_DIR", "logs"))
    if not log_dir.is_absolute():
        log_dir = ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    embedding_cache_dir = Path(os.getenv("SHOP_EMBEDDING_CACHE_DIR", ".models"))
    if not embedding_cache_dir.is_absolute():
        embedding_cache_dir = ROOT / embedding_cache_dir
    return Settings(
        database_url=os.getenv("SHOP_DATABASE_URL", DEFAULT_DATABASE_URL).strip(),
        db_pool_min=int(os.getenv("SHOP_DB_POOL_MIN", "1")),
        db_pool_max=int(os.getenv("SHOP_DB_POOL_MAX", "10")),
        redis_url=os.getenv("SHOP_REDIS_URL", DEFAULT_REDIS_URL).strip(),
        cache_enabled=_env_bool("SHOP_CACHE_ENABLED", True),
        cache_ttl_s=int(os.getenv("SHOP_CACHE_TTL_S", "300")),
        cache_namespace=os.getenv("SHOP_CACHE_NAMESPACE", "shop").strip() or "shop",
        cors_origins=_env_list(
            "SHOP_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080,http://localhost:5500,http://127.0.0.1:5500",
        ),
        log_dir=log_dir,
        logs_jsonl=log_dir / "app.jsonl",
        llm_base_url=os.getenv("SHOP_LLM_BASE_URL", "").strip().rstrip("/"),
        llm_api_key=os.getenv("SHOP_LLM_API_KEY", "").strip(),
        llm_model=os.getenv("SHOP_LLM_MODEL", "").strip(),
        llm_timeout_s=float(os.getenv("SHOP_LLM_TIMEOUT_S", "45")),
        llm_max_retries=int(os.getenv("SHOP_LLM_MAX_RETRIES", "2")),
        embedding_provider=os.getenv("SHOP_EMBEDDING_PROVIDER", "local").strip().lower(),
        embedding_model=os.getenv("SHOP_EMBEDDING_MODEL", "").strip(),
        embedding_base_url=os.getenv("SHOP_EMBEDDING_BASE_URL", "").strip().rstrip("/"),
        embedding_api_key=os.getenv("SHOP_EMBEDDING_API_KEY", "").strip(),
        embedding_query_prefix=os.getenv("SHOP_EMBEDDING_QUERY_PREFIX", ""),
        embedding_dim=int(os.getenv("SHOP_EMBEDDING_DIM", "0") or 0),
        embedding_cache_dir=embedding_cache_dir,
        embedding_batch_size=int(os.getenv("SHOP_EMBEDDING_BATCH_SIZE", "16")),
        embedding_timeout_s=float(os.getenv("SHOP_EMBEDDING_TIMEOUT_S", "20")),
        embedding_max_retries=int(os.getenv("SHOP_EMBEDDING_MAX_RETRIES", "2")),
        input_price_per_1k=float(os.getenv("SHOP_INPUT_PRICE_PER_1K", "0")),
        output_price_per_1k=float(os.getenv("SHOP_OUTPUT_PRICE_PER_1K", "0")),
        verify_ttl_s=float(os.getenv("SHOP_VERIFY_TTL_S", "600")),
        approval_ttl_s=float(os.getenv("SHOP_APPROVAL_TTL_S", "600")),
        task_wall_clock_s=float(os.getenv("SHOP_TASK_WALL_CLOCK_S", "60")),
        presales_wall_clock_s=float(os.getenv("SHOP_PRESALES_WALL_CLOCK_S", "30")),
        token_budget=int(os.getenv("SHOP_TOKEN_BUDGET", "32000")),
        token_budget_mixed=int(os.getenv("SHOP_TOKEN_BUDGET_MIXED", "48000")),
        max_input_chars=int(os.getenv("SHOP_MAX_INPUT_CHARS", "2000")),
        intent_confidence_threshold=float(os.getenv("SHOP_INTENT_CONF_THRESHOLD", "0.80")),
        simulate_verify_timeout=_env_bool("SHOP_SIMULATE_VERIFY_TIMEOUT", False),
        simulate_tool_failure=os.getenv("SHOP_SIMULATE_TOOL_FAILURE", "").strip(),
    )


def mask_dsn(dsn: str) -> str:
    """日志/接口里隐藏连接串中的密码。"""
    if "@" not in dsn or "://" not in dsn:
        return dsn
    scheme, rest = dsn.split("://", 1)
    creds, host = rest.split("@", 1)
    user = creds.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


def reset_settings_cache() -> None:
    """单测修改环境变量后调用。"""
    get_settings.cache_clear()
