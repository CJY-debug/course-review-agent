"""RAG 问答模块：检索 + 生成。

串联「问题向量化 → 检索 top4 → 拼 Prompt → 流式生成」，
依次调用 core.embed / core.store / core.llm 完成一次带引用编号的问答。
"""

from __future__ import annotations

from core.embed import get_embedding
from core.store import search_chroma
from core.llm import stream_chat

SYSTEM_PROMPT = (
    "你是一个课程复习助手，请根据以下参考资料回答问题。"
    "如果资料中没有，请说不知道。"
    "回答时必须在句末标注引用编号，如[1][2]"
)
NO_CONTENT_TEXT = "检索不到内容，资料中没有相关说明"
TOP_K = 4


async def ask_agent(question: str):
    """根据本地知识库流式回答用户问题。

    流程：
        1. 向量化问题；
        2. 检索最相似的 top4 片段；
        3. 检索不到内容，直接返回固定提示；
        4/5. 拼 Prompt：System Prompt + 给参考资料加 [1][2] 编号作为上下文；
        6. 调用 stream_chat 流式返回结果。

    Args:
        question: 用户问题。

    Yields:
        str: 回答的增量文本片段。检索不到内容时 yield 固定提示；
            向量化/检索失败时 yield 友好兜底文本。
    """
    # 1) 向量化问题，2) 检索最相似 top4
    try:
        query_embedding = (await get_embedding([question]))[0]
        hits = search_chroma(query_embedding, top_k=TOP_K)
    except Exception:
        yield "检索失败，请稍后再试。"
        return

    # 3) 检索不到内容，直接兜底
    if not hits:
        yield NO_CONTENT_TEXT
        return

    # 4/5) 拼接 Prompt：参考资料加编号作为上下文
    context = "\n".join(f"[{i}] {h['content']}" for i, h in enumerate(hits, start=1))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"参考资料：\n{context}\n\n问题：{question}"},
    ]

    # 6) 流式生成
    async for chunk in stream_chat(messages):
        yield chunk
