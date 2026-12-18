"""本地开发栈一键管理：PostgreSQL（PGlite + pglite-socket，PG 线协议）+ Redis 兼容缓存（fakeredis TCP）。

用法：
    python devstack/dev_stack.py start     # 启动数据库(5432) + Redis(6379)，等待端口就绪
    python devstack/dev_stack.py status    # 查看状态
    python devstack/dev_stack.py stop      # 停止
    python devstack/dev_stack.py env       # 打印需要导出的环境变量

说明：
- 本机没有 Docker/原生 PostgreSQL/Redis 时，用 PGlite（PostgreSQL 编译到 WASM 的完整发行版，PostgreSQL 19 协议）
  经 pglite-socket 暴露标准 TCP 端口，psycopg3 / langgraph PostgresSaver 直连即可；
- Redis 用 fakeredis 的 TCP 服务端，走标准 RESP 协议；
- 生产环境把 SHOP_DATABASE_URL / SHOP_REDIS_URL 换成真实 PostgreSQL / Redis 即可，业务代码零改动。
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE_DIR = ROOT / ".devstack"
PG_DATA = STATE_DIR / "pgdata"
PG_LOG = STATE_DIR / "pg.log"
REDIS_LOG = STATE_DIR / "redis.log"
PG_PID = STATE_DIR / "pg.pid"
REDIS_PID = STATE_DIR / "redis.pid"

PG_HOST = "127.0.0.1"
PG_PORT = int(os.getenv("DEVSTACK_PG_PORT", "5432"))
REDIS_HOST = "127.0.0.1"
REDIS_PORT = int(os.getenv("DEVSTACK_REDIS_PORT", "6379"))

DATABASE_URL = f"postgresql://postgres:postgres@{PG_HOST}:{PG_PORT}/postgres"
REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}/0"


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:  # noqa: BLE001
        return None


def _pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True)
        # Windows 的 tasklist 输出是本地代码页（中文系统为 GBK），按 utf-8 忽略错误解码，避免后台读线程抛异常
        return str(pid) in (out.stdout or b"").decode("utf-8", errors="ignore")
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _spawn(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "ab")
    kwargs: dict = {"stdout": log_file, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "cwd": str(ROOT)}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return proc.pid


def _node_bin() -> str:
    node = shutil.which("node")
    if node:
        return node
    candidates = [
        Path.home() / ".workbuddy" / "binaries" / "node",
        Path(r"C:\Program Files\nodejs"),
    ]
    for base in candidates:
        if base.exists():
            found = sorted(base.glob("**/node.exe"))
            if found:
                return str(found[0])
    raise RuntimeError("未找到 node 可执行文件（PGlite 需要 Node.js 22+）")


def _kill(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def _wait_port(port: int, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(PG_HOST, port):
            return True
        time.sleep(0.25)
    return False


def start_pg() -> bool:
    if _port_open(PG_HOST, PG_PORT):
        print(f"[devstack] PostgreSQL 已在运行：{DATABASE_URL}")
        return True
    pglite_server = HERE / "node_modules" / "@electric-sql" / "pglite-socket" / "dist" / "scripts" / "server.js"
    if not pglite_server.exists():
        raise RuntimeError("缺少 devstack/node_modules，请先在 devstack 目录执行：npm install --registry=https://registry.npmmirror.com")
    PG_DATA.mkdir(parents=True, exist_ok=True)
    pid = _spawn(
        [_node_bin(), str(pglite_server), "-d", str(PG_DATA), "-h", PG_HOST, "-p", str(PG_PORT), "-m", "10"],
        PG_LOG,
    )
    PG_PID.write_text(str(pid), encoding="utf-8")
    if not _wait_port(PG_PORT, 30):
        tail = PG_LOG.read_text(encoding="utf-8", errors="ignore")[-800:] if PG_LOG.exists() else ""
        raise RuntimeError(f"PostgreSQL 启动超时，日志：\n{tail}")
    print(f"[devstack] PostgreSQL 已启动：{DATABASE_URL}（PGlite，pid={pid}）")
    return True


def start_redis() -> bool:
    if _port_open(REDIS_HOST, REDIS_PORT):
        print(f"[devstack] Redis 已在运行：{REDIS_URL}")
        return True
    pid = _spawn([sys.executable, str(HERE / "redis_server.py"), "--host", REDIS_HOST, "--port", str(REDIS_PORT)], REDIS_LOG)
    REDIS_PID.write_text(str(pid), encoding="utf-8")
    if not _wait_port(REDIS_PORT, 15):
        tail = REDIS_LOG.read_text(encoding="utf-8", errors="ignore")[-800:] if REDIS_LOG.exists() else ""
        raise RuntimeError(f"Redis 启动超时，日志：\n{tail}")
    print(f"[devstack] Redis（fakeredis 兼容协议）已启动：{REDIS_URL}（pid={pid}）")
    return True


def stop_one(pid_file: Path, label: str) -> None:
    pid = _read_pid(pid_file)
    if pid and _pid_alive(pid):
        _kill(pid)
        print(f"[devstack] 已停止 {label}（pid={pid}）")
    else:
        print(f"[devstack] {label} 未在运行")
    try:
        pid_file.unlink()
    except OSError:
        pass


def status() -> int:
    pg_up = _port_open(PG_HOST, PG_PORT)
    redis_up = _port_open(REDIS_HOST, REDIS_PORT)
    print(f"PostgreSQL ({PG_HOST}:{PG_PORT}) : {'UP' if pg_up else 'DOWN'}")
    print(f"Redis      ({REDIS_HOST}:{REDIS_PORT}) : {'UP' if redis_up else 'DOWN'}")
    print(f"SHOP_DATABASE_URL={DATABASE_URL}")
    print(f"SHOP_REDIS_URL={REDIS_URL}")
    return 0 if (pg_up and redis_up) else 1


def print_env() -> None:
    print(f"SHOP_DATABASE_URL={DATABASE_URL}")
    print(f"SHOP_REDIS_URL={REDIS_URL}")


def main() -> int:
    parser = argparse.ArgumentParser(description="小店客服 Copilot 本地开发栈")
    parser.add_argument("command", choices=["start", "stop", "status", "env"])
    args = parser.parse_args()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if args.command == "start":
        start_pg()
        start_redis()
        print_env()
        return 0
    if args.command == "stop":
        stop_one(REDIS_PID, "Redis")
        stop_one(PG_PID, "PostgreSQL")
        return 0
    if args.command == "status":
        return status()
    print_env()
    return 0


if __name__ == "__main__":
    sys.exit(main())
