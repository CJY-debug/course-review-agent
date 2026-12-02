"""文本切片模块。

将解析出的长文本按固定长度切块，相邻块保留一定重叠，
避免语义在块边界被截断。每个切片以 dict 形式返回，
包含 chunk_id 与 content，供后续「向量化 → 入库」使用。
"""

from __future__ import annotations

CHUNK_SIZE = 200  # 每块最大字符数
OVERLAP = 50      # 相邻块重叠字符数
STEP = CHUNK_SIZE - OVERLAP  # 每次滑动步长 = 150


def split_text(text: str, prefix: str = "") -> list[dict]:
    """按 CHUNK_SIZE 切片，相邻切片重叠 OVERLAP 字符。

    Args:
        text: 待切片的完整文本。
        prefix: 可选前缀，用于保证不同文件间 chunk_id 唯一；传入后形如 '{prefix}_c1'。

    Returns:
        切片列表，形如 [{'chunk_id': 'c1', 'content': '...'}, ...]。
        空文本返回空列表；每个切片内容已去除首尾空白。
    """
    if not text:
        return []

    chunks: list[dict] = []
    index = 1
    start = 0
    total = len(text)

    while start < total:
        end = start + CHUNK_SIZE
        content = text[start:end].strip()
        if content:
            chunk_id = f"{prefix}_c{index}" if prefix else f"c{index}"
            chunks.append({"chunk_id": chunk_id, "content": content})
            index += 1
        if end >= total:
            break
        start += STEP

    return chunks
