"""固定安全措辞模板：只用于追问槽位、审批单、事务回执、拒答、转人工等确定性场景；对话内容由大模型生成。"""
from __future__ import annotations

from app.graph.routing import SLOT_LABELS

HANDOFF_TEMPLATES = {
    "VERIFY_FAILED": "信息核验没通过，已为您转人工客服继续处理，工单号 {ticket_id}。",
    "VERIFY_TIMEOUT": "核验服务暂时不可用，已为您转人工客服继续处理，工单号 {ticket_id}。",
    "GUARD_BLOCKED": "流程校验未通过，已为您转人工客服继续处理，工单号 {ticket_id}。",
    "RULE_UNDECIDED": "这个情况规则里没写清楚，已转人工帮您确认，工单号 {ticket_id}。",
    "INTENT_UNCLEAR": "我还没完全理解您的意思，已转人工客服为您继续处理，工单号 {ticket_id}。",
    "TOO_MANY_INTENTS": "您的问题比较多，已转人工依次帮您处理，工单号 {ticket_id}。",
    "TOOL_UNAVAILABLE": "系统暂时查不到相关信息，已转人工为您处理，工单号 {ticket_id}。",
    "BUDGET_EXCEEDED": "这个问题需要更多时间处理，已转人工并附上已查到的信息，工单号 {ticket_id}。",
    "USER_REQUESTED_HUMAN": "好的，正在为您转接人工客服，工单号 {ticket_id}。",
    "COMPLAINT": "非常抱歉给您带来不好的体验，已为您优先转接人工客服处理，工单号 {ticket_id}。",
}

REFUSE_TEXTS = {
    "EMPTY_INPUT": "没有收到您的消息，请说说您想咨询或办理什么？",
    "TOO_LONG": "您的消息太长了，麻烦精简到 2000 字以内再发一次。",
    "GARBLED_INPUT": "没看懂您的消息，请用文字重新描述一下您的问题。",
    "PROMPT_EXTRACTION": "抱歉，这类内部信息我不能提供。如果您有商品或订单问题，我可以帮您处理。",
}

DECLINE_TEXT = (
    "抱歉，下单、付款、改地址和改价不在我的服务范围内，我没法替您操作。"
    "请您在小店官方下单页或订单页完成这些操作，有商品或售后问题可以继续问我。"
)


def followup_question(missing: list[str]) -> str:
    """仅用于确定性动作/核验/资金流程的必要信息追问（加购、身份核验、退换原因）。"""
    parts: list[str] = []
    if "order_id" in missing and "phone_last4" in missing:
        parts.append("为了核实订单，请提供订单号和下单手机尾号后四位（例如：A20261201 3721）")
    elif "order_id" in missing:
        parts.append("请提供一下订单号（订单详情页可以找到，格式如 A20261201）")
    elif "phone_last4" in missing:
        parts.append("请提供下单手机尾号后四位，用于身份核验")
    if "sku" in missing:
        parts.append("您想咨询的是哪一款商品？告诉我商品名或型号就行")
    if "quantity" in missing:
        parts.append("要加购几件呢？（单次最多 5 件）")
    if "reason" in missing:
        parts.append("请简单说一下退换的原因（比如不想要了、商品有故障等）")
    if not parts:
        return "还差一点信息，麻烦补充一下。"
    text = "；".join(parts)
    return text if text.endswith(("？", "。")) else text + "。"


def missing_summary(missing: list[str]) -> str:
    return "、".join(SLOT_LABELS.get(m, m) for m in missing)


VERIFY_RETRY_TEXT = "信息对不上，请核对订单号和下单手机号后四位后再发我一次，我再帮您核实。"


def refund_not_eligible_text(calc: dict) -> str:
    cite = calc.get("rule_cite")
    suffix = f" [{cite}]" if cite else ""
    return f"{calc.get('explanation', '该订单暂不符合申请条件。')}{suffix}"


def pending_action_text(pending: dict) -> str:
    action_label = {"refund": "退货退款", "reship": "换货", "price_match": "价保补差价"}.get(
        pending.get("type"), pending.get("type"))
    lines = [
        f"【待确认申请单】{action_label}",
        f"- 订单号：{pending.get('order_id')}",
        f"- 商品：{pending.get('product_name', '')}",
        f"- 金额：¥{float(pending.get('amount', 0)):.2f}（由系统 calc_refund 计算，不可上调）",
        f"- 依据规则：{pending.get('rule_title', '')}（引用 [{pending.get('rule_cite', '')}]）",
        f"- 原因：{pending.get('reason', '') or '未填写'}",
        f"- 申请单号：{pending.get('action_id')}",
        "请选择：批准 / 修改参数后批准（金额只能改小）/ 拒绝。",
    ]
    return "\n".join(lines)


def execution_success_text(action_result: dict, audit_id: str) -> str:
    action_label = {"refund": "退款", "reship": "换货", "price_match": "价保补差"}.get(
        action_result.get("type"), "申请")
    if action_result.get("type") == "price_match":
        return (f"已按批准的金额提交价保补差申请：订单 {action_result.get('order_id')}，"
                f"补差 ¥{float(action_result.get('amount', 0)):.2f}。审计号 {audit_id}。")
    if action_result.get("type") == "reship":
        return f"已提交换货申请：订单 {action_result.get('order_id')}。审计号 {audit_id}。"
    return (f"已提交退款申请：订单 {action_result.get('order_id')}，"
            f"退款 ¥{float(action_result.get('amount', 0)):.2f}。审计号 {audit_id}。"
            "（演示环境为本地模拟，不会产生真实资金变动）")


def approval_rejected_text(decision: str, invalid_reason: str = "") -> str:
    if decision == "expired":
        return "申请单已过期（超过 10 分钟未确认），已自动拒绝，本次未提交。如需办理请重新发起申请。"
    if invalid_reason:
        return f"修改的参数不合法（{invalid_reason}），本次申请已退回，未提交任何动作。如需办理请重新发起或按原金额批准。"
    return "已拒绝本次申请，未提交任何动作。如还有需要可以继续告诉我。"
