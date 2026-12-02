"""出题模块：基于本地资料生成单项选择题。

流程：检索 topic 相关资料 → 让大模型基于资料生成 num 道单选 →
用正则提取输出中的 JSON 代码块 → try-except 解析并校验 →
解析失败重试一次 → 仍失败返回固定提示。
"""

from __future__ import annotations

import json
import re

from core.embed import get_embedding
from core.store import search_chroma
from core.llm import stream_chat

QUIZ_SYSTEM_PROMPT = (
    "你是一个课程复习助手。请根据给定的参考资料，生成单项选择题。"
    "只能输出 JSON，禁止输出任何多余文字、解释或前缀。"
)
NO_CONTENT_TEXT = "检索不到内容，资料中没有相关说明"
TOP_K = 4
MAX_ATTEMPTS = 2  # 原始 1 次 + 解析失败重试 1 次


def _extract_json(text: str):
    """三级提取 JSON：① 直接解析 ② ```json 代码块 ③ 首 { 到末 }。失败抛 ValueError。"""
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError("无法从输出中解析出 JSON")


def _parse_quiz(raw: str) -> list[dict]:
    """解析并校验大模型输出，返回题目列表；不合法则抛 ValueError。"""
    data = _extract_json(raw)

    if isinstance(data, dict):
        questions = data.get("questions")
    else:
        questions = data
    if not isinstance(questions, list) or not questions:
        raise ValueError("JSON 中缺少 questions 列表")

    result = []
    for q in questions:
        if not isinstance(q, dict):
            raise ValueError("题目必须是对象")

        stem = q.get("stem")
        options = q.get("options")
        answer = q.get("answer")
        explanation = q.get("explanation")
        source_refs = q.get("source_refs", [])

        if not isinstance(stem, str) or not stem.strip():
            raise ValueError("题干非法")
        if not isinstance(options, list) or len(options) < 2:
            raise ValueError("选项非法")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("答案非法")
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("解析非法")
        if not isinstance(source_refs, list):
            source_refs = []

        result.append(
            {
                "stem": stem.strip(),
                "options": options,
                "answer": answer.strip().upper(),
                "explanation": explanation.strip(),
                "source_refs": source_refs,
            }
        )
    return result


def _build_quiz_messages(context: str, topic: str, num: int) -> list:
    """构造出题 Prompt，强制要求输出指定结构的 JSON。"""
    example = {
        "questions": [
            {
                "stem": "题干",
                "options": ["A. xxx", "B. xxx", "C. xxx", "D. xxx"],
                "answer": "A",
                "explanation": "解析",
                "source_refs": [1],
            }
        ]
    }
    example_str = json.dumps(example, ensure_ascii=False, indent=2)

    user = (
        f"参考资料：\n{context}\n\n"
        f"请根据以上参考资料，围绕“{topic}”生成 {num} 道单项选择题。\n"
        "要求：严格只输出一个 JSON 对象，字段名与结构必须与下面一致：\n"
        f"{example_str}\n"
        "说明：answer 必须是 A/B/C/D 之一；source_refs 是该题依据的参考资料编号"
        "（对应上面的 [1][2]...，可多个）；题目必须完全基于参考资料，不得编造。"
    )
    return [
        {"role": "system", "content": QUIZ_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


async def _llm_generate(messages: list) -> str:
    """调用流式接口并拼成完整字符串（出题需要整段 JSON，不走流式返回）。"""
    parts = []
    async for chunk in stream_chat(messages):
        parts.append(chunk)
    return "".join(parts)


async def generate_quize(topic: str, num: int = 3):
    """基于本地资料生成 num 道单项选择题。

    Args:
        topic: 出题主题。
        num: 生成题目数量，默认 3。

    Returns:
        list[dict]: 校验通过的题目列表，每道含
            stem / options / answer / explanation / source_refs。
        str: 检索不到内容、检索失败，或解析两次都失败时的固定提示文本
            （"生成失败，请再试一次"）。
    """
    # 1) 检索与 topic 相关的资料
    try:
        query_embedding = (await get_embedding([topic]))[0]
        hits = search_chroma(query_embedding, top_k=TOP_K)
    except Exception:
        return "检索失败，请稍后再试。"

    if not hits:
        return NO_CONTENT_TEXT

    context = "\n".join(f"[{i}] {h['content']}" for i, h in enumerate(hits, start=1))
    messages = _build_quiz_messages(context, topic, num)

    # 2) 生成 + 解析，解析失败重试一次
    for attempt in range(MAX_ATTEMPTS):
        raw = await _llm_generate(messages)
        try:
            return _parse_quiz(raw)
        except Exception:
            if attempt < MAX_ATTEMPTS - 1:
                continue

    return "生成失败，请再试一次"
