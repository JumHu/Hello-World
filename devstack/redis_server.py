"""本地开发 Redis（RESP 协议兼容服务端，基于 fakeredis.TcpFakeServer）。

用途：本机没有 Docker / 原生 Redis 时，用纯 Python 跑一个监听 TCP 的 Redis 协议服务端，
让后端照常走 redis-py 客户端（REDIS_URL=redis://127.0.0.1:6379/0）。
生产环境请把 SHOP_REDIS_URL 指向真实 Redis / 云 Redis，代码无需改动。

用法：python devstack/redis_server.py [--host 127.0.0.1] [--port 6379]
"""
from __future__ import annotations

import argparse
import signal
import sys

from fakeredis import TcpFakeServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Redis 协议兼容开发服务器（fakeredis）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6379)
    args = parser.parse_args()
    server = TcpFakeServer((args.host, args.port))
    print(f"[devstack] Redis 兼容服务已启动：redis://{args.host}:{args.port}/0", flush=True)

    def _stop(*_args) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[devstack] Redis 兼容服务已停止", flush=True)


if __name__ == "__main__":
    sys.exit(main())
