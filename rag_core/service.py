"""
公共服务层：分类 + 检索的统一入口
Agent 图节点与流式接口共用，避免两处逻辑重复
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_core.retriever import get_retriever
from rag_core.agent_router import get_router, resolve_chunk_types
from rag_core.query_parser import parse_query_structured
from config import DATA_DIR


def _to_standard_name(herb: str) -> str:
    """
    别名 → 标准名，检索时用标准名才能命中古籍 chunk。
    - 一对一（金银花→忍冬）：返回标准名
    - 一对多（同名异药，如 处石→磁石/玄石）：返回全部标准名用空格连接，检索时都搜
    - 查不到：原样返回
    """
    try:
        with open(os.path.join(DATA_DIR, "herb_alias.json"), "r", encoding="utf-8") as f:
            alias_map = json.load(f)
        v = alias_map.get(herb, herb)
        if isinstance(v, list):
            return " ".join(v)  # "磁石 玄石" —— 同名异药，两个都搜
        return v
    except Exception:
        return herb


def classify_and_retrieve(query: str) -> tuple[str, list[str], list[str] | None, list[dict]]:
    """
    意图分类 + 检索，返回 (intent, herb_names, sub_intent, chunks)。
    多药材时走 LLM 结构化拆解（L3），单药材/症状走常规检索。
    """
    router = get_router()
    retriever = get_retriever()
    intent, herb_names, sub_intent = router.classify(query)

    if intent == "herb_query" and len(herb_names) >= 2:
        # 多药材：LLM 拆解 → 按"药材-意图"配对分别检索合并
        items = parse_query_structured(query, herb_names)
        merged_chunks = [] #存放所有子查询的检索结果（合并后）
        seen = set() # 内容指纹集合，用来去重
        for item in items:
            herb = _to_standard_name(item["herb"])  # 别名→标准名，避免"金银花"查不到"忍冬"chunk
            item_sub = item.get("sub_intent")
            sub_query = f"{herb} {item_sub}" if item_sub else herb
            target = resolve_chunk_types([item_sub] if item_sub else None)
            for c in retriever.search(sub_query, chunk_types=target):
                key = c["content"][:100]
                if key not in seen:
                    seen.add(key) #记录指纹
                    merged_chunks.append(c)
        # 过滤：只保留该药材自己的 chunk（混合检索可能召回无关药材的 chunk）
        # 注意展开一对多：_to_standard_name 可能返回 "磁石 玄石"，要拆成单个标准名
        standard_names = set()
        for item in items:
            for name in _to_standard_name(item["herb"]).split():
                standard_names.add(name)
        #每个chunk的药材名是否在允许名单里面
        merged_chunks = [c for c in merged_chunks if c["herb_name"] in standard_names]
        merged_chunks.sort(key=lambda c: c["score"], reverse=True)
        chunks = merged_chunks[:5 * len(items)]
    elif intent == "herb_query":
        target = resolve_chunk_types(sub_intent)
        # 同样做别名→标准名映射
        if herb_names:
            standard_query = " ".join(_to_standard_name(h) for h in herb_names) + " " + query
            chunks = retriever.search(standard_query, chunk_types=target)
            # 单药材也按药材过滤：混合检索可能混入"方剂提到但非目标"的药材 chunk
            # 注意展开一对多：_to_standard_name 可能返回 "磁石 玄石"，要拆成单个标准名
            allow = set()
            for h in herb_names:
                for name in _to_standard_name(h).split():
                    allow.add(name)
            chunks = [c for c in chunks if c["herb_name"] in allow]
        else:
            chunks = retriever.search(query, chunk_types=target)
    elif intent == "symptom_query":
        chunks = retriever.search(query, chunk_types=["C_主治发明", "D_附方配伍"])
    else:
        chunks = []  # out_of_domain 不搜

    return intent, herb_names, sub_intent, chunks
