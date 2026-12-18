"""一键启动脚本：在 IDE 里直接运行本文件即可拉起全部本地服务（PostgreSQL + Redis + FastAPI + 前端）。

用法：
    python start.py              # 启动全部并保持运行；Ctrl+C 关闭全部（含数据库/缓存）
    python start.py stop         # 清理残留服务（开发栈 + 未退出的旧后端/前端）
    python start.py status       # 查看四个组件状态
    python start.py --no-browser # 启动后不自动打开浏览器

说明：
- 后端（FastAPI）与前端静态服务都跑在本进程的后台线程里，所以 IDE 的「运行 / 停止」按钮就能一起控制；
- 本地 PostgreSQL（PGlite）与 Redis（fakeredis）由 devstack/dev_stack.py 以独立进程管理（数据在 .devstack/）；
- 所有配置来自项目根目录 .env（由 app/infra/settings.py 自动加载）。
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_HOST = "127.0.0.1"
API_PORT = int(os.getenv("SHOP_API_PORT", "8000"))
WEB_HOST = "127.0.0.1"
WEB_PORT = int(os.getenv("SHOP_WEB_PORT", "5173"))
PG_PORT = int(os.getenv("DEVSTACK_PG_PORT", "5432"))
REDIS_PORT = int(os.getenv("DEVSTACK_REDIS_PORT", "6379"))
DEVSTACK = ROOT / "devstack" / "dev_stack.py"
FRONTEND_DIR = ROOT / "frontend"


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _run_devstack(command: str) -> int:
    proc = subprocess.run([sys.executable, str(DEVSTACK), command], cwd=str(ROOT))
    return int(proc.returncode)


def _get_json(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 仅访问 127.0.0.1
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _check_prereqs() -> None:
    pglite_server = (
        ROOT / "devstack" / "node_modules" / "@electric-sql" / "pglite-socket"
        / "dist" / "scripts" / "server.js"
    )
    if not pglite_server.exists():
        raise RuntimeError(
            "缺少 devstack/node_modules：请先在 devstack 目录执行 "
            "npm install --registry=https://registry.npmmirror.com"
        )
    if not (FRONTEND_DIR / "index.html").exists():
        raise RuntimeError("缺少 frontend/index.html，无法启动前端")
    if not (ROOT / ".env").exists():
        print("[提示] 未找到 .env，将使用代码默认配置（可复制 .env.example 为 .env 后修改）")


class _QuietStaticHandler(SimpleHTTPRequestHandler):
    """前端静态服务：屏蔽每个请求的访问日志，保持 IDE 输出面板干净。"""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def start_all(open_browser: bool = True) -> int:
    _check_prereqs()
    if _port_open(API_HOST, API_PORT):
        print(f"[启动] 端口 {API_PORT} 已被占用：可能上次启动的实例还在运行。先执行 python start.py stop 再启动。")
        return 1
    if _port_open(WEB_HOST, WEB_PORT):
        print(f"[启动] 端口 {WEB_PORT} 已被占用：可能上次启动的实例还在运行。先执行 python start.py stop 再启动。")
        return 1
    from app.infra.brain import llm_config_problem
    from app.rag.embedder import embedding_info

    llm_problem = llm_config_problem()
    if llm_problem:
        print(f"[警告] {llm_problem}")
        print("       服务仍会启动，但 /api/chat 在配置好对话模型前会返回 503；前端状态栏会显示「未配置模型」。")
    emb_info = embedding_info()
    if not emb_info.get("configured"):
        print(f"[警告] 知识库向量化未配置：{emb_info.get('problem')}")
        print("       知识库检索会返回 503；配置 .env 的 SHOP_EMBEDDING_* 后执行 .venv/Scripts/python -m app.rag.ingest。")
    else:
        print(f"[启动] 嵌入模型：{emb_info['provider']} / {emb_info['model']}（{emb_info['dim'] or '?'} 维）")

    print("[启动] 1/3 启动本地 PostgreSQL + Redis ...")
    if _run_devstack("start") != 0:
        print("[启动] 开发栈启动失败，请查看上方日志。")
        return 1

    print("[启动] 2/3 启动 FastAPI 后端 ...")
    import uvicorn

    from app.api.main import app as fastapi_app

    server = uvicorn.Server(uvicorn.Config(fastapi_app, host=API_HOST, port=API_PORT, log_level="info"))
    api_thread = threading.Thread(target=server.run, name="uvicorn", daemon=True)
    api_thread.start()
    deadline = time.time() + 25
    while time.time() < deadline:
        if getattr(server, "started", False):
            break
        if not api_thread.is_alive():
            break
        time.sleep(0.2)
    if not getattr(server, "started", False):
        print("[启动] 后端启动失败（常见原因：数据库连不上 / 端口被占），请查看上方报错。")
        _run_devstack("stop")
        return 1

    print("[启动] 3/3 启动前端静态服务 ...")
    health = _get_json(f"http://{API_HOST}:{API_PORT}/api/health", timeout=5.0) or {}
    emb_health = health.get("embedding") or {}
    if emb_health and not emb_health.get("consistent"):
        print(f"[警告] {emb_health.get('problem') or '知识库向量与当前嵌入模型不一致'}")
        print("       请执行 .venv/Scripts/python -m app.rag.ingest 重新向量化入库。")
    try:
        httpd = ThreadingHTTPServer(
            (WEB_HOST, WEB_PORT), partial(_QuietStaticHandler, directory=str(FRONTEND_DIR))
        )
        httpd.daemon_threads = True
    except OSError as exc:
        print(f"[启动] 前端端口 {WEB_PORT} 绑定失败：{exc}")
        server.should_exit = True
        api_thread.join(timeout=10)
        _run_devstack("stop")
        return 1
    web_thread = threading.Thread(target=httpd.serve_forever, name="frontend", daemon=True)
    web_thread.start()

    web_url = f"http://{WEB_HOST}:{WEB_PORT}/"
    print()
    print("=" * 62)
    print("  小店客服 Copilot 已启动")
    print(f"  前端工作台 : {web_url}")
    print(f"  后端文档   : http://{API_HOST}:{API_PORT}/docs")
    print(f"  健康检查   : http://{API_HOST}:{API_PORT}/api/health")
    print("  停止服务   : 在本终端按 Ctrl+C（或点 IDE 的停止按钮）")
    print("=" * 62)
    if open_browser:
        try:
            webbrowser.open(web_url)
        except Exception:  # noqa: BLE001 打不开浏览器不影响服务
            pass

    exit_code = 0
    try:
        while True:
            time.sleep(0.5)
            if not api_thread.is_alive():
                print("[运行] 后端线程已退出，停止全部服务。")
                exit_code = 1
                break
    except KeyboardInterrupt:
        print("\n[停止] 收到中断，正在关闭 ...")
    finally:
        server.should_exit = True
        api_thread.join(timeout=10)
        httpd.shutdown()
        httpd.server_close()
        web_thread.join(timeout=3)
        _run_devstack("stop")
        print("[停止] 已全部关闭。")
    return exit_code


def stop_all() -> int:
    rc = _run_devstack("stop")
    busy = []
    for label, host, port in (("后端", API_HOST, API_PORT), ("前端", WEB_HOST, WEB_PORT)):
        if _port_open(host, port):
            busy.append((label, port))
    if busy:
        for label, port in busy:
            print(f"[停止] {label}端口 {port} 仍被占用（多为手动启动的旧进程）。")
        print("       Windows 查看并关闭：netstat -ano | findstr \"LISTENING\" | findstr "
              + " ".join(str(p) for _, p in busy))
        print("       然后：taskkill /PID <PID> /T /F")
        return 1
    print("[停止] 已全部关闭。" if rc == 0 else "[停止] 已停止开发栈，但 devstack 返回了非零退出码。")
    return 0 if rc == 0 else 1


def show_status() -> int:
    pg_up = _port_open("127.0.0.1", PG_PORT)
    redis_up = _port_open("127.0.0.1", REDIS_PORT)
    api_up = _port_open(API_HOST, API_PORT)
    web_up = _port_open(WEB_HOST, WEB_PORT)

    def label(ok: bool) -> str:
        return "UP" if ok else "DOWN"

    print(f"PostgreSQL ({PG_PORT}) : {label(pg_up)}")
    print(f"Redis      ({REDIS_PORT}) : {label(redis_up)}")
    if api_up:
        health = _get_json(f"http://{API_HOST}:{API_PORT}/api/health")
        if health:
            db_ok = (health.get("database") or {}).get("ok")
            cache = health.get("cache") or {}
            print(f"FastAPI    ({API_PORT}) : UP  (database={db_ok}, cache={cache.get('backend')}/{cache.get('ok')})")
        else:
            print(f"FastAPI    ({API_PORT}) : UP  (健康检查暂不可用，可能刚启动)")
    else:
        print(f"FastAPI    ({API_PORT}) : DOWN")
    print(f"前端静态站 ({WEB_PORT}) : {label(web_up)}" + (f"  http://{WEB_HOST}:{WEB_PORT}/" if web_up else ""))
    return 0 if (pg_up and redis_up and api_up and web_up) else 1


def main() -> int:
    # IDE 控制台多为管道，默认块缓冲会让日志很久不刷新；切到行缓冲保证实时可见
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(description="小店客服 Copilot 一键启动（IDE 运行按钮 / 终端均可）")
    parser.add_argument("command", nargs="?", default="start", choices=["start", "stop", "status"])
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()
    try:
        if args.command == "start":
            return start_all(open_browser=not args.no_browser)
        if args.command == "stop":
            return stop_all()
        return show_status()
    except RuntimeError as exc:
        print(f"[错误] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
