"""命令行对话入口（M0 起可用）：流式逐字打印回复，审批卡片支持 批准 / 改金额后批准 / 拒绝。"""
from __future__ import annotations

import argparse
import sys
import time

from app.graph.build import App, get_interrupt_payload
from app.infra.brain import LLMError, llm_configured
from app.infra.cache import reset_cache_singleton
from app.infra.obs import new_id
from app.infra.phrasing import pending_action_text
from app.infra.store import reset_store_singleton
from app.rag.embedder import EmbeddingError


def _type_print(text: str, delay: float = 0.008) -> None:
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        if delay:
            time.sleep(delay)
    sys.stdout.write("\n")


def _render(result: dict, verbose: bool = False) -> dict | None:
    payload = get_interrupt_payload(result)
    if payload and payload.get("type") == "approval_request":
        print("\n客服助手（申请单已暂停，等待确认）：")
        print(pending_action_text(payload.get("pending_action") or {}))
        return payload
    answer = result.get("final_answer") or ""
    print("\n客服助手：")
    _type_print(answer)
    if verbose:
        intent = result.get("intent") or {}
        print(f"[trace] intent={intent.get('primary')} conf={intent.get('confidence')} "
              f"ticket={result.get('ticket_id')} audit={result.get('audit_id')} "
              f"tokens={result.get('tokens_used')} degraded={result.get('degraded_flags')}")
        for call in result.get("tool_calls_log") or []:
            print(f"[tool] {call.get('tool')} ok={call.get('ok')} args={call.get('args')}")
    return None


def _ask_approval(pending: dict, user_id: str) -> dict:
    print(f"\n请确认申请单 {pending.get('action_id')}（原金额 ¥{float(pending.get('amount', 0)):.2f}）：")
    while True:
        choice = input("审批> [y]批准  [e]修改金额后批准（只能改小）  [n]拒绝：").strip().lower()
        if choice in {"y", "yes", "批准"}:
            return {"decision": "approved", "by": user_id}
        if choice in {"n", "no", "拒绝"}:
            return {"decision": "rejected", "by": user_id}
        if choice in {"e", "edit", "改"}:
            raw = input("新的金额（元）：").strip()
            try:
                amount = float(raw)
            except ValueError:
                print("金额格式不对，请重新选择。")
                continue
            return {"decision": "edited", "edited_params": {"amount": amount}, "by": user_id}
        print("请输入 y / e / n。")


def main() -> None:
    parser = argparse.ArgumentParser(description="小店客服 Copilot CLI")
    parser.add_argument("--thread", default=None, help="会话 thread_id（默认新建）")
    parser.add_argument("--user", default="u_demo", help="操作人 user_id")
    parser.add_argument("--verbose", action="store_true", help="显示意图/工具/审计等过程信息")
    parser.add_argument("--no-stream", action="store_true", help="关闭逐字打印")
    args = parser.parse_args()

    global _type_print
    if args.no_stream:
        def _type_print(text: str, delay: float = 0.0) -> None:  # type: ignore[misc]
            print(text)
    app = App()
    thread_id = args.thread or new_id("th")
    print(f"小店客服 Copilot（对话模型：{'已配置' if llm_configured() else '未配置，请检查 .env'}；thread_id={thread_id}）")
    print("输入 /new 新建会话，/exit 退出。")
    while True:
        try:
            user_input = input("\n顾客> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not user_input:
            continue
        if user_input in {"/exit", "exit", "quit"}:
            print("再见。")
            break
        if user_input == "/new":
            thread_id = new_id("th")
            print(f"已新建会话 thread_id={thread_id}")
            continue
        try:
            result = app.invoke(user_input, thread_id, user_id=args.user)
            payload = _render(result, verbose=args.verbose)
            while payload is not None:
                response = _ask_approval(payload.get("pending_action") or {}, args.user)
                result = app.resume(thread_id, response)
                payload = _render(result, verbose=args.verbose)
        except LLMError as exc:
            print(f"\n[对话模型不可用] {exc}")
        except EmbeddingError as exc:
            print(f"\n[知识库向量化不可用] {exc}")
    app.close()
    reset_cache_singleton()
    reset_store_singleton()


if __name__ == "__main__":
    main()
