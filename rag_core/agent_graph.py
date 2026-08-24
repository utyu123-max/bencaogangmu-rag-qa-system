"""
LangGraph Agent：编排 RAG 全流程为状态图
"""
import sys
import os
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_core.agent_router import get_router
from rag_core.service import classify_and_retrieve
from rag_core.llm_prompt import generate_answer, strip_markdown


# ====== Agent 状态 ======
class RAGState(TypedDict):
    query: str                 #问题
    intent: str                #意图
    herb_names: list[str]      #命中的药材名列表（支持跨药并列）
    sub_intent: list[str] | None     #子意图列表
    chunks: List[dict]         #检索的片段
    answer: str                #最终答案
    error: str                 #错误


# ====== 节点函数 ======

def node_classify(state: RAGState) -> RAGState:
    """意图分类节点"""
    #获取全局单例意图识别器
    router = get_router()
    intent, herb_names, sub_intent = router.classify(state["query"])
    return {
        **state,
        "intent": intent,
        "herb_names": herb_names,
        "sub_intent": sub_intent,
    }


def node_domain_guard(state: RAGState) -> RAGState:
    """领域外拦截"""
    return {
        **state,
        "answer": "抱歉，我是《本草纲目》古籍文献助手，只能回答中医药、药材、病症相关的问题。请尝试问一种药材（如「甘草」）或描述身体症状（如「咳嗽痰多」）。",
        "chunks": [],
    }


def node_retrieve(state: RAGState) -> RAGState:
    """检索节点：调用公共服务层（多药材拆解 + 单药/症状常规检索）"""
    intent, herb_names, sub_intent, chunks = classify_and_retrieve(state["query"])
    return {**state, "intent": intent, "herb_names": herb_names, "sub_intent": sub_intent, "chunks": chunks}

def node_generate(state: RAGState) -> RAGState:
    """生成节点：LLM 生成回答"""
    if not state["chunks"]:
        return {**state, "answer": "未检索到相关古籍内容，请尝试更具体的描述。"}

    answer = generate_answer(
        state["query"],
        state["chunks"],
        state["intent"],
        state.get("herb_names", []),
        state.get("sub_intent"),
    )
    return {**state, "answer": strip_markdown(answer)}


# ====== 条件路由 ======

def route_after_classify(state: RAGState) -> str:
    """根据意图决定下一步"""
    if state["intent"] == "out_of_domain":
        return "domain_guard"
    return "retrieve"


# ====== 构建图 ======

def build_graph() -> StateGraph:
    """构建 LangGraph 状态图"""
    graph = StateGraph(RAGState)

    graph.add_node("classify", node_classify)
    graph.add_node("domain_guard", node_domain_guard)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("generate", node_generate)
    ## 2. 设置流程起点
    graph.set_entry_point("classify")

    graph.add_conditional_edges("classify", route_after_classify, {
        "domain_guard": "domain_guard",
        "retrieve": "retrieve",
    })

    graph.add_edge("retrieve", "generate")
    graph.add_edge("domain_guard", END)
    graph.add_edge("generate", END)

    return graph.compile()


# ====== 全局单例 ======
_agent = None

def get_agent():
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


def run_query(query: str) -> dict:
    """执行一次查询，返回完整结果"""
    agent = get_agent()
    result = agent.invoke({"query": query.strip(), "intent": "", "herb_names": [], "chunks": [], "answer": "", "error": ""})
    return result
