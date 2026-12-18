import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.infra.cache import get_cache, reset_cache_singleton  # noqa: E402
from app.infra.settings import reset_settings_cache  # noqa: E402
from app.infra.store import reset_store_singleton  # noqa: E402
from app.rag.embedder import reset_embedding_state  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _node_bin() -> str:
    node = shutil.which("node")
    if node:
        return node
    for base in [Path.home() / ".workbuddy" / "binaries" / "node", Path(r"C:\Program Files\nodejs")]:
        if base.exists():
            found = sorted(base.glob("**/node.exe"))
            if found:
                return str(found[0])
    raise RuntimeError("单测需要 Node.js 运行临时 PGlite（PostgreSQL 协议）")


@pytest.fixture(scope="session")
def pglite_url(tmp_path_factory):
    """测试会话专属的临时 PostgreSQL（PGlite + pglite-socket）。"""
    data_dir = tmp_path_factory.mktemp("pgdata")
    port = _free_port()
    server_js = ROOT / "devstack" / "node_modules" / "@electric-sql" / "pglite-socket" / "dist" / "scripts" / "server.js"
    if not server_js.exists():
        raise RuntimeError("缺少 devstack/node_modules，请先在 devstack 目录执行 npm install")
    log_path = data_dir / "pg.log"
    log_file = open(log_path, "ab")
    proc = subprocess.Popen(
        [_node_bin(), str(server_js), "-d", str(data_dir), "-h", "127.0.0.1", "-p", str(port), "-m", "10"],
        stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT),
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                break
        except OSError:
            time.sleep(0.2)
    else:
        proc.terminate()
        raise RuntimeError("测试用 PostgreSQL（PGlite）启动超时")
    try:
        yield f"postgresql://postgres:postgres@127.0.0.1:{port}/postgres"
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:  # noqa: BLE001
            proc.kill()
        try:
            log_file.close()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(scope="session")
def redis_url():
    """测试会话专属的 Redis 兼容服务端（fakeredis TCP，标准 RESP 协议）。"""
    from fakeredis import TcpFakeServer

    server = TcpFakeServer(("127.0.0.1", 0))
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"redis://{host}:{port}/0"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def isolated_env(pglite_url, redis_url, tmp_path, monkeypatch):
    monkeypatch.setenv("SHOP_DATABASE_URL", pglite_url)
    monkeypatch.setenv("SHOP_REDIS_URL", redis_url)
    monkeypatch.setenv("SHOP_LOG_DIR", str(tmp_path / "logs"))
    # 测试环境使用假模型配置（chat_completion 由 fake_llm 替换），绝不读取/访问真实 key
    monkeypatch.setenv("SHOP_LLM_BASE_URL", "https://llm.test/v1")
    monkeypatch.setenv("SHOP_LLM_API_KEY", "sk-test-only")
    monkeypatch.setenv("SHOP_LLM_MODEL", "test-model")
    monkeypatch.delenv("SHOP_LLM_PROVIDER", raising=False)
    # 单测强制使用确定性哈希向量（384 维、零依赖、不下载模型），真实嵌入模型由 test_embedder 单独覆盖
    monkeypatch.setenv("SHOP_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("SHOP_EMBEDDING_MODEL", "")
    monkeypatch.setenv("SHOP_CACHE_ENABLED", "1")
    monkeypatch.setenv("SHOP_SIMULATE_VERIFY_TIMEOUT", "0")
    monkeypatch.setenv("SHOP_SIMULATE_TOOL_FAILURE", "")
    reset_embedding_state()
    reset_store_singleton()
    reset_cache_singleton()
    reset_settings_cache()
    yield
    reset_embedding_state()
    reset_store_singleton()
    reset_cache_singleton()
    reset_settings_cache()


@pytest.fixture
def fake_llm(monkeypatch):
    """把 brain.chat_completion 换成测试假模型（不联网、不消耗真实额度）。"""
    from app.infra import brain
    from fake_llm import fake_chat_completion

    monkeypatch.setattr(brain, "chat_completion", fake_chat_completion)
    return fake_chat_completion


@pytest.fixture
def app(isolated_env, fake_llm):
    from app.graph.build import App
    from data.seed_db import ensure_seeded

    application = App(auto_seed=False)
    application.store.reset_all()
    ensure_seeded(application.store)
    cache = get_cache()
    cache.bump_namespace("rag")
    cache.bump_namespace("catalog")
    yield application
    application.close()


@pytest.fixture
def store(app):
    return app.store
