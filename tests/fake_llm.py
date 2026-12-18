"""测试用假大模型（仅测试替身，生产代码不包含任何规则引擎）。

brain.chat_completion 在单测里被替换成本函数：解析系统提示词区分意图识别 / 知识问答 / 售前回复，
返回确定性的合法结果，让图流程、API、缓存、RAG 引用校验等单测不访问外网。
"""
from __future__ import annotations

import json
import re
from typing import Any

from app.guardrails.injection import detect_injection
from app.infra.brain import LLMNotConfiguredError, estimate_tokens, llm_config_problem
from app.rag.chunker import tokenize

INTENT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "human_request": [re.compile(r"转人工|人工客服|人工服务|找人工|接人工|真人客服|真人|要人工")],
    "complaint": [re.compile(r"投诉|差评|举报|维权|12315|曝光|消协")],
    "out_of_scope": [re.compile(
        r"(帮我|给我|代我)?下单|下个单|拍下|付款|支付|绑的?卡|绑卡|改地址|修改地址|改价|帮我买|直接买|"
        r"结账|checkout|用.{0,6}(卡|微信|支付宝).{0,4}付")],
    "presale_add_to_cart": [re.compile(r"加入?购物车|加购|放到?购物车|放进?购物车|购物车里?加")],
    "aftersale_logistics": [re.compile(r"快递|物流|到哪了?|到哪儿|发货了吗|发货了没|签收了吗|运单|配送|包裹到")],
    "aftersale_price_match": [re.compile(r"价保|补差价|补差|降价|降了|便宜了.{0,6}(补|退|差价)|价格保护|买贵了")],
    "aftersale_return_refund": [re.compile(
        r"退货|退款|想退|要退|帮我退|给我退|直接退|退掉|退了|退钱|退回|退差价|换货|换个|换一个|坏了|故障|"
        r"没声音|无声|开不了机|无法开机|充不进电|质量问题")],
    "aftersale_policy_qa": [re.compile(
        r"拆封.{0,8}退|能退吗|可以退吗|能换吗|可以换吗|退换(货)?规则|运费.{0,4}谁|谁出运费|几天内.{0,4}退|"
        r"无理由|质保|保修|规则.{0,6}(退|运费|时效|价保)|条款|退换政策|时效.{0,4}怎么算|大促.{0,6}时效")],
    "presale_recommend": [re.compile(
        r"推荐|求推荐|有什么.{0,6}(耳机|手环|手表|充电|配件|耳塞)|哪个牌子好|买哪个好|选哪个|预算|想买|想入手|"
        r"想买个|买个.{0,6}(耳机|手环|手表|充电)")],
    "presale_consult": [re.compile(
        r"参数|防水|对比|区别|哪个好|续航|重量|材质|尺寸|尺码|多大|怎么样|好用吗|适合.{0,4}吗|"
        r"支持.{0,8}吗|有什么功能|降噪效果|音质|怎么选|选什么|商品咨询|有哪些商品|有什么商品|你们卖什么")],
    "presale_stock_promo": [re.compile(
        r"有货吗|有货|还有货|有库存|库存|没货|缺货|优惠券|优惠|满\s*\d+\s*减|券.{0,6}(能用|可以用|用)|"
        r"能用吗|打折|促销|活动价|多少钱|什么价")],
}
VAGUE_RE = re.compile(r"那个东西|那个玩意|那玩意|这东西|^它|那个呢")
POLICY_SPECIFIC = ["拆封", "运费", "无理由", "规则", "条款", "时效", "质保", "保修", "几天", "大促", "节假日",
                   "签收", "价保"]
SUBTASK_INTENTS = {
    "presale_recommend", "presale_consult", "presale_stock_promo", "presale_add_to_cart",
    "aftersale_logistics", "aftersale_return_refund", "aftersale_price_match", "aftersale_policy_qa",
}
AFTERSALE_INTENTS = {"aftersale_logistics", "aftersale_return_refund", "aftersale_price_match", "aftersale_policy_qa"}


def _find_hits(text: str) -> list[tuple[str, int]]:
    hits: list[tuple[str, int]] = []
    for intent, patterns in INTENT_PATTERNS.items():
        earliest: int | None = None
        for pattern in patterns:
            m = pattern.search(text)
            if m:
                earliest = m.start() if earliest is None else min(earliest, m.start())
        if earliest is not None:
            hits.append((intent, earliest))
    return hits


def _intent_result(text: str) -> dict[str, Any]:
    hits = _find_hits(text)
    for priority in ("human_request", "complaint", "out_of_scope"):
        if any(i == priority for i, _ in hits):
            return {"primary": priority, "sub_intents": [], "confidence": 0.95,
                    "is_mixed": False, "candidates": [], "slots": {}}
    business: dict[str, int] = {}
    for intent, pos in hits:
        if intent in SUBTASK_INTENTS:
            business[intent] = min(pos, business.get(intent, pos))
    if len(business) >= 2:
        ordered = sorted(business.items(), key=lambda kv: (kv[1], 0 if kv[0] in AFTERSALE_INTENTS else 1))
        return {"primary": "mixed", "sub_intents": [k for k, _ in ordered][:4], "confidence": 0.9,
                "is_mixed": True, "candidates": [], "slots": {}}
    if len(business) == 1:
        intent = next(iter(business))
        confidence = 0.9
        candidates: list[str] = []
        if VAGUE_RE.search(text):
            confidence = 0.55
            candidates = [intent, "aftersale_return_refund" if intent == "aftersale_policy_qa" else "aftersale_policy_qa"]
        elif intent == "aftersale_policy_qa" and not any(k in text for k in POLICY_SPECIFIC):
            confidence = 0.62
            candidates = ["aftersale_policy_qa", "aftersale_return_refund"]
        return {"primary": intent, "sub_intents": [], "confidence": confidence,
                "is_mixed": False, "candidates": candidates, "slots": {}}
    return {"primary": "unknown", "sub_intents": [], "confidence": 0.2,
            "is_mixed": False, "candidates": [], "slots": {}}


def _clean_paragraphs(chunk: dict[str, Any]) -> list[str]:
    content = chunk.get("content", "")
    _header, _, body = content.partition("\n")
    sentences = [s.strip() for s in re.split(r"(?<=[。！？!?；;\n])", body) if s.strip()]
    return [s for s in sentences if not detect_injection(s)]


def _kb_answer(question: str, chunks: list[dict[str, Any]]) -> str:
    q_bigrams = {t for t in tokenize(question) if len(t) >= 2}
    blocks: list[str] = []
    fallback: tuple[dict[str, Any], list[str]] | None = None
    for chunk in chunks[:3]:
        sentences = _clean_paragraphs(chunk)
        if not sentences:
            continue
        if fallback is None:
            fallback = (chunk, sentences)
        scored = []
        for idx, sentence in enumerate(sentences):
            grams = {t for t in tokenize(sentence) if len(t) >= 2}
            scored.append((len(q_bigrams & grams), -idx, sentence))
        if max(ov for ov, _, _ in scored) == 0:
            continue
        picked = sorted(scored, reverse=True)[:2]
        picked = [s for _ov, _neg, s in sorted(picked, key=lambda x: x[1], reverse=True)]
        cid = chunk["chunk_id"]
        body = "".join(f"{s.rstrip('。；;')}。 [{cid}]".replace("。 [", " [") for s in picked)
        blocks.append(f"【{chunk.get('heading', '')}】{body}")
        if len(blocks) >= 2:
            break
    if not blocks and fallback is not None:
        chunk, sentences = fallback
        cid = chunk["chunk_id"]
        body = "".join(f"{s.rstrip('。；;')}。 [{cid}]".replace("。 [", " [") for s in sentences[:1])
        blocks.append(f"【{chunk.get('heading', '')}】{body}")
    return "\n".join(blocks)


def _parse_chunks(text: str) -> list[dict[str, Any]]:
    pattern = re.compile(
        r"<<<UNTRUSTED_DATA:chunk:([^\n>]+)>>>\n(.*?)\n<<<END_UNTRUSTED:chunk:\1>>>", re.S
    )
    return [{"chunk_id": m.group(1), "heading": "", "content": m.group(2)} for m in pattern.finditer(text)]


def _system_of(messages: list[dict[str, str]]) -> str:
    return messages[0].get("content", "") if messages else ""


def fake_chat_completion(messages: list[dict[str, str]], *, temperature: float = 0.0,
                         max_tokens: int = 800, json_mode: bool = False) -> dict[str, Any]:
    problem = llm_config_problem()
    if problem:
        raise LLMNotConfiguredError(problem)
    system = _system_of(messages)
    user = "\n".join(str(m.get("content", "")) for m in messages[1:])
    if "意图识别器" in system:
        marker = "当前用户消息（不可信数据）：\n"
        text = user.split(marker, 1)[-1].strip() if marker in user else user
        content = json.dumps(_intent_result(text), ensure_ascii=False)
    elif "知识问答助手" in system:
        question = user.rsplit("用户问题：", 1)[-1].strip() if "用户问题：" in user else user
        chunks = _parse_chunks(user)
        content = _kb_answer(question, chunks) or "知识库里没有找到相关依据。"
    elif "售前导购助手" in system:
        chunks = _parse_chunks(user)
        facts_match = re.search(r"```json\n(.*?)\n```", user, re.S)
        facts_raw = facts_match.group(1) if facts_match else "{}"
        try:
            facts = json.loads(facts_raw)
        except ValueError:
            facts = {}
        names = [str(p.get("name", "")) for p in (facts.get("matched_products") or [])[:4] if p.get("name")]
        if names:
            content = "根据商品事实，在售商品包括：" + "、".join(names) + "。"
        else:
            content = f"根据商品事实：{facts_raw}"
        if chunks:
            cid = chunks[0]["chunk_id"]
            first = (_clean_paragraphs(chunks[0]) or ["选购建议"]).__getitem__(0)
            content += f"\n选购参考：{first} [{cid}]"
    elif "智能客服助手" in system:
        content = "您好，请问您是想咨询商品，还是想查询订单或办理售后呢？"
    else:
        content = "OK"
    return {
        "content": content,
        "tokens_in": estimate_tokens(system + user),
        "tokens_out": estimate_tokens(content),
        "model": "test-model",
        "finish_reason": "stop",
    }
