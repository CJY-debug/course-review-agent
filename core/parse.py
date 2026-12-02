"""文档解析模块：PDF / Word 文本提取。

依据《课程资料复习 Agent（MVP 版）》：
    - PDF 使用 pypdf 逐页抽取文本；
    - Word 使用 python-docx 遍历段落 + 表格抽取文本；
    - 两者统一产出纯文本字符串，供后续「切片 → 向量化 → 入库」共用同一套流水线。

本模块提供两个核心函数：
    - parse_pdf(path)  -> str  解析 PDF
    - parse_word(path) -> str  解析 Word（仅 .docx）

约定：解析成功返回提取到的文本字符串；解析失败或提取结果为空时抛出异常
（调用方可按需 catch 后转成 None）。区分两类异常便于给出友好提示：
    - ParseError      : 文件缺失 / 无法打开 / 格式不支持等解析失败
    - EmptyTextError  : 解析成功但未提取到文本（疑似扫描件 / 空文档）
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - 依赖缺失时在运行时给出明确提示
    PdfReader = None

try:
    from docx import Document
except ImportError:  # pragma: no cover
    Document = None

PathLike = Union[str, Path]


class ParseError(Exception):
    """文档解析失败（文件缺失、无法打开、损坏、格式不支持等）。"""


class EmptyTextError(ParseError):
    """解析成功但未提取到任何文本（如扫描件 / 图片型 PDF、空文档）。"""


def _resolve(path: PathLike) -> Path:
    """校验路径并返回 Path 对象，路径非法时抛出 ParseError。"""
    p = Path(path)
    if not p.exists():
        raise ParseError(f"文件不存在：{p}")
    if not p.is_file():
        raise ParseError(f"不是有效文件：{p}")
    return p


def parse_pdf(path: PathLike) -> str:
    """解析 PDF 文件，逐页抽取文本，返回合并后的纯文本字符串。

    Args:
        path: PDF 文件路径。

    Returns:
        提取到的文本（已去除首尾空白，页与页之间用空行分隔）。

    Raises:
        ParseError: 文件缺失、无法打开，或未安装 pypdf。
        EmptyTextError: 未提取到任何文本（疑似扫描件 / 图片型 PDF，MVP 暂不支持 OCR）。
    """
    if PdfReader is None:
        raise ParseError("未安装 pypdf，请先执行：pip install pypdf")

    p = _resolve(path)

    try:
        reader = PdfReader(str(p))
    except Exception as exc:
        raise ParseError(f"PDF 打开失败，文件可能已损坏或加密：{exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            # 单页抽取失败不中断整份文档，跳过该页继续（提取不到即为空，最终统一判定）
            continue
        if text.strip():
            pages.append(text.strip())

    full_text = "\n\n".join(pages).strip()
    if not full_text:
        raise EmptyTextError(
            "该 PDF 未提取到文本，可能是扫描件或图片型 PDF，MVP 暂不支持 OCR。"
        )
    return full_text


def parse_word(path: PathLike) -> str:
    """解析 Word（.docx）文件，遍历段落与表格，返回纯文本字符串。

    仅支持 .docx；老版 .doc 不支持（需另存为 .docx 后再上传）。

    Args:
        path: Word 文件路径。

    Returns:
        提取到的文本（段落与表格按行拼接，单元格以制表符分隔）。

    Raises:
        ParseError: 文件缺失、无法打开、非 .docx 格式，或未安装 python-docx。
        EmptyTextError: 未提取到任何文本（空文档）。
    """
    if Document is None:
        raise ParseError("未安装 python-docx，请先执行：pip install python-docx")

    p = _resolve(path)
    if p.suffix.lower() != ".docx":
        raise ParseError("仅支持 .docx 格式，请将文件另存为 .docx 后再上传。")

    try:
        doc = Document(str(p))
    except Exception as exc:
        raise ParseError(f"Word 文件打开失败，文件可能已损坏：{exc}") from exc

    blocks: list[str] = []

    # 1) 段落文本
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    # 2) 表格文本：按行拼接，单元格用制表符分隔，便于保留表格结构
    for table in doc.tables:
        for row in table.rows:
            row_text = "\t".join(cell.text.strip() for cell in row.cells).strip()
            if row_text:
                blocks.append(row_text)

    full_text = "\n".join(blocks).strip()
    if not full_text:
        raise EmptyTextError("该 Word 文档未提取到文本，可能为空文档。")
    return full_text
