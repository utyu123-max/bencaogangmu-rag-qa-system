"""
步骤四向量化入库脚本：使用百炼 Embedding 模型将 Chunk 向量化存入 Chroma
"""
import json
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import PROCESSED_DIR, CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME, DASHSCOPE_API_KEY
import chromadb
from chromadb.config import Settings
from dashscope import TextEmbedding


def get_embedding(text: str) -> list[float]:
    """调用百炼 Embedding API 获取向量"""
    import dashscope
    resp = TextEmbedding.call(
        model=TextEmbedding.Models.text_embedding_v3,
        api_key=DASHSCOPE_API_KEY,
        input=text,
    )
    if resp.status_code == 200:
        """
        resp.output["embeddings"]：接口返回的向量列表，支持批量传入多段文本
        [0]：当前只传了一段文本，取第一条结果
        ["embedding"]：取出浮点向量数组，函数返回给上层入库脚本
        """
        return resp.output["embeddings"][0]["embedding"]
    else:
        raise Exception(f"Embedding API 错误: {resp.code} - {resp.message}")


def batch_embed(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """批量获取 Embedding，带限速重试"""
    #存储最终全部文本的向量结果，最终返回
    embeddings = []
    #待向量化文本总条数，用于计算进度
    total = len(texts)

    for i in range(0, total, batch_size):
        #切片截取当前批次文本列表
        batch = texts[i:i + batch_size]
        #存放当前批次内所有文本的向量
        batch_embs = []
        #内层循环：遍历当前批次里每一条单独文本，逐条调用单条 embedding 接口
        for text in batch:
            #最多重试三次
            for retry in range(3):
                try:
                    emb = get_embedding(text)
                    batch_embs.append(emb)
                    break
                except Exception as e:
                    if retry == 2:
                        print(f"  失败 (重试{retry+1}次): {str(e)[:50]}")
                        batch_embs.append([0.0] * 1024)  # 填充兜底向量
                    else:
                        time.sleep(1)
        embeddings.extend(batch_embs)

        progress = min(i + batch_size, total)
        print(f"  Embedding 进度: {progress}/{total}")
        #如果不是最后一批休眠处理防止请求频率过高触发 API 限流报错，降低接口 429 限流风险。
        if i + batch_size < total:
            time.sleep(0.5)  # API 限速

    return embeddings


def main():
    print("=" * 50)
    print("向量化入库：Chunk → Embedding → Chroma")
    print("=" * 50)

    if not DASHSCOPE_API_KEY:
        print("错误：请在 .env 文件中设置 DASHSCOPE_API_KEY")
        return

    # 加载分块数据
    chunks_path = os.path.join(PROCESSED_DIR, "chunks.json")
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"加载 {len(chunks)} 个 Chunk")

    # 准备文档内容和元数据
    texts = [c["content"] for c in chunks]
    metadatas = [
        {
            "herb_name": c["herb_name"],
            "chunk_type": c["chunk_type"],
            "category": c["category"],
            "source": c["source"],
        }
        for c in chunks
    ]
    #为每条分块生成唯一 ID，格式化 chunk_0001、chunk_0002，保证向量库每条数据主键唯一。
    ids = [f"chunk_{i:04d}" for i in range(len(chunks))]

    # Embedding
    print(f"\n开始向量化（百炼 text-embedding-v3）...")
    embeddings = batch_embed(texts)
    print(f"完成向量化：{len(embeddings)} 个")

    # 存入 Chroma
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(
        path=CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False), #关闭 Chroma 匿名数据上报，保护本地古籍数据。
    )

    # 删除旧 collection（如果存在）
    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
        print(f"已删除旧 Collection: {CHROMA_COLLECTION_NAME}")
    except Exception:
        pass

    #新建空白向量集合，附加描述元数据，区分多项目向量库。
    collection = client.create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"description": "本草纲目 RAG 向量库"},
    )

    # 批量存入
    batch_size = 50
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )
        print(f"  入库: {i}-{end}")

    count = collection.count()
    print(f"\n向量库记录数：{count}")
    print(f"持久化路径：{CHROMA_PERSIST_DIR}")
    print("\n向量化入库完成！")


if __name__ == "__main__":
    main()
