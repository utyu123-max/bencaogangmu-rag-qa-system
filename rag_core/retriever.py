"""
混合检索器：BM25 关键词检索 + 向量相似度检索 → RRF 融合
"""
import json
import os
import sys
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import chromadb
from rank_bm25 import BM25Okapi
import jieba
from config import (
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME,
    VECTOR_TOP_K, BM25_TOP_K, FUSION_TOP_K, RERANK_TOP_K,
    DASHSCOPE_API_KEY, PROCESSED_DIR,
)
from dashscope import TextEmbedding


class HybridRetriever:
    """BM25 + 向量 RRF 混合检索器"""

    def __init__(self):
        # Chroma 客户端
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        #获取已经建好的 herb_rag 集合；
        self.collection = self.client.get_collection(CHROMA_COLLECTION_NAME)

        # 加载所有文档用于 BM25
        chunks_path = os.path.join(PROCESSED_DIR, "chunks.json")
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.all_chunks = json.load(f)
        #只提取每一条 chunk 的正文文本，用来构建 BM25 索引；
        self.documents = [c["content"] for c in self.all_chunks]
        #直接保存完整 chunk 字典；
        self.metadatas = [c for c in self.all_chunks]

        # BM25 分词：jieba 对每条古籍文本做中文分词
        tokenized_docs = [list(jieba.cut(doc)) for doc in self.documents]
        #构建稀疏检索索引
        self.bm25 = BM25Okapi(tokenized_docs)

        print(f"HybridRetriever 初始化: {self.collection.count()} 向量, {len(self.documents)} 文档")
    #对用户问题做向化
    def _get_embedding(self, text: str) -> List[float]:
        """获取查询向量"""
        resp = TextEmbedding.call(
            model=TextEmbedding.Models.text_embedding_v3,
            api_key=DASHSCOPE_API_KEY,
            input=text,
        )
        if resp.status_code == 200:
            return resp.output["embeddings"][0]["embedding"]
        raise Exception(f"Embedding 错误: {resp.message}")

    def vector_search(self, query: str, top_k: int = VECTOR_TOP_K) -> List[Tuple[int, float]]:
        """向量相似度检索"""
        query_emb = self._get_embedding(query)
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["distances"],
        )
        """
        {
        "ids": [["chunk_0012", "chunk_0005", "chunk_0033"]],
        "distances": [[0.12, 0.25, 0.31]] #对应的余弦距离
        }
        """
        #用来存放最终 (下标,相似度) 二元组结果。
        indices = []
        for i, raw_id in enumerate(results["ids"][0]):
            idx = int(raw_id.split("_")[1]) #chunk_0012->['chunk']['0012']->12
            #相似度=1-余弦距离
            score = 1.0 - results["distances"][0][i] if results["distances"] else 0
            indices.append((idx, score))
        return indices

    def bm25_search(self, query: str, top_k: int = BM25_TOP_K) -> List[Tuple[int, float]]:
        """BM25 关键词检索"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)
        # 取 top_k
        #(0, 0.0), (1, 2.3), (2, 5.1), (3, 1.4) ...降序排序
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        # 归一化到 [0,1]
        #获得最高得分，没有返回1.0
        max_s = max(s[1] for s in ranked) if ranked else 1.0
        if max_s <= 0:
            max_s = 1.0  # 防止除零
        #归一化得分=本轮最高得分/当前文档原始得分
        return [(idx, s / max_s) for idx, s in ranked]

    def rrf_fusion(
        self,
        #向量检索结果 [(idx, similarity), ...]，已经按相似度从高到低排好序
        vec_results: List[Tuple[int, float]],
        #BM25 检索结果 [(idx, score), ...]，按关键词相关性从高到低排好序
        bm25_results: List[Tuple[int, float]],
        k: int = 60,
    ) -> List[Tuple[int, float]]:
        """RRF (Reciprocal Rank Fusion) 融合排序"""
        #是字典，key = chunk 下标 idx，value = 当前累计 RRF 分数。
        scores = {}

        for rank, (idx, _) in enumerate(vec_results, start=1):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank)

        for rank, (idx, _) in enumerate(bm25_results, start=1):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank)
        #分数从大到小降序排列。
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:FUSION_TOP_K]

    def rerank(self, query: str, candidate_indices: List[int]) -> List[Tuple[int, float]]:
        #通过过滤后的索引数组去查找相关切片文档进行语义精准打分
        candidates = [self.all_chunks[idx]["content"] for idx in candidate_indices]
        if not candidates:
            return []

        try:
            import dashscope
            resp = dashscope.TextReRank.call(
                model="qwen3-rerank",
                query=query,
                documents=candidates,
                top_n=RERANK_TOP_K,
            )
            if resp.status_code == 200:
                #始化结果容器，用来存放(全局文档索引, 得分)。
                results = []
                for item in resp.output["results"]:
                    #接口返回的item["index"]，是传入 documents 数组内的局部下标
                    idx = candidate_indices[item["index"]]
                    score = item["relevance_score"]
                    results.append((idx, score))
                return results
        except Exception:
            pass

        # 降级：直接返回 RRF 结果的前 top_k
        return [(idx, 0.5) for idx in candidate_indices[:RERANK_TOP_K]]

    def search(
        self, query: str, chunk_types: List[str] = None
    ) -> List[dict]:
        """
        混合检索主入口：BM25 + 向量 → RRF → Cross-Encoder 重排序
        """
        # 第一步：双路粗排
        vec_results = self.vector_search(query)
        bm25_results = self.bm25_search(query)
        fused = self.rrf_fusion(vec_results, bm25_results)

        # 类型过滤（先过滤再重排，保证类型正确）
        filtered = []
        for idx, score in fused:
            #根据全局索引取出完整切片数据，all_chunks保存全部文档切片
            chunk = self.all_chunks[idx]
            # 1. chunk_types 不为空当,前分片的chunk_type 不在用户指定列表里
            if chunk_types and chunk["chunk_type"] not in chunk_types:
                continue
            filtered.append((idx, score))

        # 第二步：Cross-Encoder 精排
        if filtered:
            #列表推导式：只提取候选文档索引数组
            candidate_indices = [idx for idx, _ in filtered]
            reranked = self.rerank(query, candidate_indices)
        else:
            reranked = []

        # 组装结果
        results = []
        for idx, score in reranked:
            chunk = self.all_chunks[idx]
            results.append({
                "herb_name": chunk["herb_name"],
                "chunk_type": chunk["chunk_type"],
                "content": chunk["content"],
                "score": round(score, 4),
                "category": chunk["category"],
            })

        return results


# 全局单例
_retriever = None

def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
