"""向量化模块：调用阿里云百炼（DashScope）在线 Embedding API（批量）。

使用 httpx 异步调用 OpenAI 兼容接口，从项目根目录 .env 读取
DASHSCOPE_API_KEY。支持批量向量化：一次传入多条文本，内部按
BATCH_SIZE 分批（text-embedding-v3 同步接口单次最多 10 条），
多批并发请求，返回与输入顺序一致的向量列表。

错误步骤约定：
    步骤1 读取 API Key（.env）
    步骤2 请求 Embedding 接口（连接 / 超时 / 状态码）
    步骤3 解析响应（提取向量）
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path

import httpx

# ---------- 配置 ----------
EMBEDDING_MODEL = "text-embedding-v3"
EMBEDDING_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
DIMENSIONS = 1024    # text-embedding-v3 可选 1024/768/512/256/128/64，入库维度需保持一致
BATCH_SIZE = 10      # 同步接口单次请求最多 10 条文本
MAX_CONCURRENCY = 5  # 同时并发请求的批次数
TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=30.0, pool=10.0)

# 项目根目录的 .env 路径（core/embed.py 的上一级目录）
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_api_key() -> str:
    """读取 DASHSCOPE_API_KEY：优先环境变量，其次项目根目录 .env。"""
    key = os.environ.get("DASHSCOPE_API_KEY")
    if key:
        return key

    if not _ENV_PATH.exists():
        raise ValueError(f"未找到 .env 文件（期望路径：{_ENV_PATH}）")

    for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "DASHSCOPE_API_KEY" and v.strip():
            return v.strip()

    raise ValueError(".env 中未找到 DASHSCOPE_API_KEY（或该值为空）")


async def _embed_batch(texts: list[str], api_key: str) -> list[list[float]]:
    """对一批（≤ BATCH_SIZE）文本发起一次请求，返回等长向量列表。"""
    payload = {
        "model": EMBEDDING_MODEL,
        "input": texts,  # 数组形式，最多 BATCH_SIZE 条
        "dimensions": DIMENSIONS,
        "encoding_format": "float",
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # ---- 步骤2：请求接口 ----
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(EMBEDDING_URL, json=payload, headers=headers)
            resp.raise_for_status()
    except httpx.TimeoutException as exc:
        print(f"[embed] 步骤2（请求接口）超时：connect={TIMEOUT.connect}s read={TIMEOUT.read}s | {exc}")
        raise
    except httpx.ConnectError as exc:
        print(f"[embed] 步骤2（请求接口）连接失败，请检查网络：{exc}")
        raise
    except httpx.HTTPStatusError as exc:
        print(
            f"[embed] 步骤2（请求接口）返回非 2xx 状态码 {exc.response.status_code}，"
            f"响应内容：{exc.response.text}"
        )
        raise
    except httpx.RequestError as exc:
        print(f"[embed] 步骤2（请求接口）请求异常：{exc}")
        raise

    # ---- 步骤3：解析响应 ----
    try:
        data = resp.json()["data"]
    except Exception as exc:
        print(f"[embed] 步骤3（解析响应）异常：{exc}，原始返回：{resp.text[:500]}")
        raise ValueError("Embedding 响应解析失败") from exc

    # 按 index 排序，保证向量顺序与输入一致
    try:
        items = sorted(data, key=lambda d: d.get("index", 0))
        embeddings = [item["embedding"] for item in items]
    except (KeyError, TypeError, AttributeError) as exc:
        print(f"[embed] 步骤3（解析响应）缺少字段，原始返回：{resp.text[:500]}")
        raise ValueError("Embedding 响应缺少向量字段") from exc

    if len(embeddings) != len(texts):
        print(f"[embed] 步骤3（解析响应）数量不一致：期望 {len(texts)}，实际 {len(embeddings)}")
        raise ValueError("Embedding 返回的向量数量与输入不一致")

    return embeddings


async def get_embedding(
    texts: list[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> list[list[float]]:
    """批量向量化，返回与输入顺序一致的向量列表。

    Args:
        texts: 待向量化的文本列表（任意长度，内部按 BATCH_SIZE 分批并发请求）。
        on_progress: 可选回调，每完成一批时调用 on_progress(done, total)，
            供外部展示进度（如 Streamlit 进度条）。

    Returns:
        list[list[float]]: 每个文本对应的向量，长度与 texts 一致。

    Raises:
        ValueError: 输入为空 / 含空文本、API Key 缺失、响应结构不合法等。
        httpx.HTTPError: 网络 / 超时 / 非 2xx 状态码等请求失败（已打印步骤）。
    """
    if not texts:
        return []

    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("输入包含空文本，无法生成向量")

    # ---- 步骤1：读取 API Key ----
    try:
        api_key = _load_api_key()
    except ValueError as exc:
        print(f"[embed] 步骤1（读取 API Key）失败：{exc}")
        raise

    # 分批（单次请求最多 BATCH_SIZE 条），多批并发
    batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    done = 0

    async def one(batch: list[str]) -> list[list[float]]:
        nonlocal done
        async with sem:
            vecs = await _embed_batch(batch, api_key)
        done += 1
        if on_progress is not None:
            on_progress(done, len(batches))
        return vecs

    results = await asyncio.gather(*[one(b) for b in batches])

    # 展平并保持原顺序
    return [vec for batch_result in results for vec in batch_result]
