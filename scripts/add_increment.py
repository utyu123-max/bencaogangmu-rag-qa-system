"""
增量入库脚本：支持新增古籍文本追加到已有向量库
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import chromadb
from dashscope import TextEmbedding
from config import (
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME,
    DASHSCOPE_API_KEY, PROCESSED_DIR,
)


def get_embedding(text: str) -> list[float]:
    """获取文本向量"""
    resp = TextEmbedding.call(
        model=TextEmbedding.Models.text_embedding_v3,
        api_key=DASHSCOPE_API_KEY,
        input=text,
    )
    if resp.status_code == 200:
        return resp.output["embeddings"][0]["embedding"]
    raise Exception(f"Embedding API 错误: {resp.message}")


def add_chunks(chunks: list[dict]):
    """将新的 Chunk 列表追加到向量库"""
    if not chunks:
        print("没有需要入库的 Chunk")
        return

    # 加载现有 chunks
    chunks_path = os.path.join(PROCESSED_DIR, "chunks.json")
    with open(chunks_path, "r", encoding="utf-8") as f:
        existing = json.load(f)

    # 生成新的 ID，避免冲突
    start_id = len(existing)

    # 连接 Chroma
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_collection(CHROMA_COLLECTION_NAME)

    texts = [c["content"] for c in chunks]
    metadatas = [
        {"herb_name": c["herb_name"], "chunk_type": c["chunk_type"], "category": c["category"]}
        for c in chunks
    ]
    ids = [f"chunk_{start_id + i:04d}" for i in range(len(chunks))]

    # 向量化
    print(f"向量化 {len(chunks)} 个新 Chunk...")
    embeddings = []
    for i, text in enumerate(texts):
        for retry in range(3):
            try:
                emb = get_embedding(text)
                embeddings.append(emb)
                break
            except Exception as e:
                if retry == 2:
                    raise
                time.sleep(1)
        if (i + 1) % 10 == 0:
            print(f"  进度: {i + 1}/{len(texts)}")

    # 批量入库
    batch_size = 50
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )

    # 合并到 chunks.json
    existing.extend(chunks)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    print(f"增量入库完成：新增 {len(chunks)} 个 Chunk")
    print(f"向量库总计：{collection.count()} 条")
    print(f"Chunk 文件总计：{len(existing)} 条")


if __name__ == "__main__":
    print("增量入库脚本")
    print("用法：在脚本中指定新的 chunks 数据，或从其他数据源导入。")
    print("当前仅作为模块导入使用。")
