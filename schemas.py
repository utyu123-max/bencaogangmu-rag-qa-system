from pydantic import BaseModel
from typing import Optional


class ChunkItem(BaseModel):
    """检索到的单个原文片段"""
    herb_name: str
    chunk_type: str
    content: str
    score: float
    category: str


class QueryResult(BaseModel):
    """问答响应模型"""
    query: str
    intent: str
    intent_label: str
    herb_name: Optional[str] = None
    sub_intent: Optional[list[str]] = None
    chunks: list[ChunkItem] = []
    answer: str
    total_chunks: int


class QueryRequest(BaseModel):
    """问答请求模型"""
    q: str
