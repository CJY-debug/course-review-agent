"""大模型调用模块：DeepSeek 对话 API（流式）。

使用 httpx 异步调用 OpenAI 兼容的 DeepSeek 接口，从项目根目录 .env 读取
DEEPSEEK_API_KEY，以 async generator 支持流式输出。

兜底策略（对应需求「API 超时与重试」）：
    - 超时 30 秒（connect 10 秒）；
    - 5xx / 429 自动重试 1 次（原始 1 次 + 重试 1 次，共 2 次）；
    - 重试仍失败、或遇到不可重试的 4xx（如 400/401），yield 固定兜底文本。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

# ---------- 配置 ----------
MODEL = "deepseek-chat"
API_URL = "https://api.deepseek.com/chat/completions"
TIMEOUT = httpx.Timeout(30.0, connect=10.0)  # 默认 30s，connect 单独 10s
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 2  # 原始 1 次 + 重试 1 次
FALLBACK_TEXT = "服务器繁忙，请稍后再试。"

# 项目根目录的 .env 路径（core/llm.py 的上一级目录）
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _load_api_key() -> str:
    """读取 DEEPSEEK_API_KEY：优先环境变量，其次项目根目录 .env。"""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key

    if not _ENV_PATH.exists():
        raise ValueError(f"未找到 .env 文件（期望路径：{_ENV_PATH}）")

    for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "DEEPSEEK_API_KEY" and v.strip():
            return v.strip()

    raise ValueError(".env 中未找到 DEEPSEEK_API_KEY（或该值为空）")


def _extract_delta(data_str: str) -> str:
    """从 SSE data 行中提取增量文本内容；失败或为空返回空字符串。"""
    try:
        obj = json.loads(data_str)
    except json.JSONDecodeError:
        return ""
    try:
        delta = obj["choices"][0]["delta"]
    except (KeyError, IndexError, TypeError):
        return ""
    content = delta.get("content")
    return content if content else ""


async def stream_chat(messages: list):
    """流式调用 DeepSeek，逐段 yield 生成的文本。

    Args:
        messages: OpenAI 格式的消息列表，形如
            [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]。

    Yields:
        str: 增量文本片段；请求最终失败时 yield 固定兜底文本 FALLBACK_TEXT。
    """
    api_key = _load_api_key()

    payload = {"model": MODEL, "messages": messages, "stream": True}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                async with client.stream("POST", API_URL, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            return
                        token = _extract_delta(data)
                        if token:
                            yield token
            return  # 流正常读完，结束生成器

        except httpx.HTTPStatusError as exc:
            # 不可重试的 4xx（400/401 等）直接兜底，不重试
            if exc.response.status_code not in RETRY_STATUS:
                yield FALLBACK_TEXT
                return
        except httpx.RequestError:
            pass  # 超时 / 连接失败等网络错误，属于可重试

        # 可重试错误走到这里：最后一次尝试则兜底，否则进入下一轮重试
        if attempt == MAX_ATTEMPTS - 1:
            yield FALLBACK_TEXT
            return
