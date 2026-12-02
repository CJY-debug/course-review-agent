"""存储模块：Chroma 向量库的写入与检索。

- add_to_chroma: 把切片文本、元数据、向量写入本地 Chroma（持久化到 ./data/chroma）。
- search_chroma: 按向量检索最相似的 top_k 个结果，返回文本内容与相似度得分。

说明：chromadb 为同步库，本模块两个函数均为同步函数；调用方若在
异步流程中使用（如 embed 的 get_embedding 是异步的），自行按需桥接。
"""

from __future__ import annotations

from pathlib import Path

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None

# ---------- 配置 ----------
BASE_DIR = Path(__file__).resolve().parent.parent
PERSIST_DIR = str(BASE_DIR / "data" / "chroma")  # 持久化路径：项目根目录 ./data/chroma
COLLECTION_NAME = "course_documents"

_client = None
_collection = None


def _get_collection():
    """惰性初始化 Chroma 客户端与集合（余弦距离空间）。"""
    global _client, _collection
    if chromadb is None:
        raise ImportError("未安装 chromadb，请先执行：pip install chromadb")

    if _collection is None:
        _client = chromadb.PersistentClient(path=PERSIST_DIR)
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def add_to_chroma(chunks: list[dict], embeddings: list[list[float]]) -> int:
    """将切片文本、元数据与向量写入本地 Chroma 集合。

    Args:
        chunks: 切片列表，形如 [{'chunk_id': 'c1', 'content': '...', ...额外元数据}, ...]。
        embeddings: 与 chunks 一一对应的向量列表。

    Returns:
        成功写入的条数。

    Raises:
        ValueError: chunks 为空，或 chunks 与 embeddings 数量不一致。
        chromadb.errors.*: 写入失败时由 Chroma 抛出。
    """
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks 与 embeddings 数量不一致：{len(chunks)} != {len(embeddings)}"
        )

    ids = [str(c["chunk_id"]) for c in chunks]
    documents = [c["content"] for c in chunks]

    # 除 chunk_id / content 外的键作为元数据；全为空时传 None 避免 Chroma 校验问题
    metadatas = [
        {k: v for k, v in c.items() if k not in ("chunk_id", "content")}
        for c in chunks
    ]
    if not any(metadatas):
        metadatas = None

    collection = _get_collection()
    # 用 upsert：同一 chunk_id 重复写入时覆盖而非报错，保证重复建库幂等
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(ids)


def search_chroma(query_embedding: list[float], top_k: int = 4) -> list[dict]:
    """按向量检索最相似的 top_k 个结果。

    Args:
        query_embedding: 查询文本的向量。
        top_k: 返回的结果数量，默认 4。

    Returns:
        [{'chunk_id': ..., 'content': ..., 'score': ...}, ...]，
        按相似度从高到低排序；score 为余弦相似度（1 - 余弦距离），越大越相似。
        集合为空或无可返回时返回空列表。
    """
    collection = _get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]

    hits: list[dict] = []
    for i in range(len(ids)):
        content = documents[i] if i < len(documents) else ""
        distance = distances[i] if i < len(distances) else 1.0
        hits.append(
            {
                "chunk_id": ids[i],
                "content": content,
                "score": round(1.0 - distance, 4),
            }
        )
    return hits
