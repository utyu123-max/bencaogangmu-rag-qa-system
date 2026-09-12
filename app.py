"""
《本草纲目》古籍智能问答系统 - FastAPI 后端
"""
import re
import sys
import os
import shutil

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from jinja2 import Environment, FileSystemLoader
from rag_core.agent_graph import run_query
from rag_core.service import classify_and_retrieve
from rag_core.llm_prompt import (build_prompt_for_stream, generate_stream,
                                 get_safety_suffix, wants_comparison, build_display_name_map)
from schemas import QueryResult, QueryRequest, ChunkItem
import asyncio
#FastAPI 应用初始化
app = FastAPI(title="本草纲目 RAG 问答系统", version="3.0")

# 启动时清缓存
#递归遍历当前代码文件所在目录下所有文件夹；root:当前文件路径，dirs当前目录下的子文件列表，files文件列表
for root, dirs, files in os.walk(os.path.dirname(__file__)):
    #遍历子文件夹，匹配 Python 编译缓存文件夹 __pycache__.
    for d in dirs:
        if d == "__pycache__":
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)

# Jinja2 HTML 模板渲染环境初始化
_tpl_env = Environment(loader=FileSystemLoader(os.path.join(os.path.dirname(__file__), "templates")))

#封装模板渲染工具函数
def render(template_name: str, **kwargs) -> HTMLResponse:
    tpl = _tpl_env.get_template(template_name)
    return HTMLResponse(tpl.render(**kwargs))

#get路由访问首页
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    #渲染首页模板，初始无问答结果，result=None，页面只展示输入框。
    return render("index.html", request=request, result=None)

#. 问答提交 POST 接口 /query
@app.post("/query", response_class=HTMLResponse)
async def query(request: Request, q: str = Form(...)):
    # LangGraph Agent 一键执行全流程
    state = run_query(q.strip())
    result = build_result(state)
    #再次渲染首页，把完整问答结果注入 HTML 模板，页面展示提问、分类、参考古籍、AI 回答。
    return render("index.html", request=request, result=result.model_dump())


@app.post("/query/stream")
async def query_stream(request: Request, q: str = Form(...)):
    """流式 SSE 查询：classify+retrieve → 流式 LLM 生成"""
    query = q.strip()

    # 第一步：意图分类 + 检索
    intent, herb_names, sub_intent, chunks = classify_and_retrieve(query)
    label = {"herb_query": "药材查询", "symptom_query": "病症问诊", "out_of_domain": "领域外问题"}.get(intent, intent)
    herb_name_label = "、".join(herb_names) if herb_names else None

    async def event_stream():
        # 发送元数据事件
        import json
        #SSE 标准格式规则
        yield f"data: {json.dumps({'type': 'meta', 'intent': intent, 'label': label, 'herb_name': herb_name_label, 'chunks_count': len(chunks)}, ensure_ascii=False)}\n\n"

        if not chunks and intent == "out_of_domain":
            yield f"data: {json.dumps({'type': 'text', 'content': '抱歉，我是《本草纲目》古籍文献助手，只能回答中医药、药材、病症相关的问题。请尝试问一种药材（如甘草）或描述身体症状（如咳嗽痰多）。'}, ensure_ascii=False)}\n\n"
        elif not chunks:
            yield f"data: {json.dumps({'type': 'text', 'content': '未检索到相关古籍内容，请尝试更具体的描述。'}, ensure_ascii=False)}\n\n"
        else:
            #调用前面封装的 Prompt 构造函数，生成给大模型的完整提示词。
            prompt = build_prompt_for_stream(query, chunks, intent, sub_intent, herb_names)
            # 表头用用户询问的药材名（问"金银花"就写【金银花】，不写古籍正名【忍冬】）
            rename_map = build_display_name_map(herb_names)
            # 用户没主动要求对比时，流式输出中一旦出现"对比说明"段落即截断
            for text in generate_stream(prompt, drop_compare=not wants_comparison(query),
                                        rename_map=rename_map):
                yield f"data: {json.dumps({'type': 'text', 'content': text}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0)  # 让出控制权，保证非阻塞

            # 追加安全提示
            safety = get_safety_suffix(herb_names)
            yield f"data: {json.dumps({'type': 'text', 'content': safety}, ensure_ascii=False)}\n\n"

        # 发送 chunk 溯源数据
        sources = [{"herb_name": c["herb_name"], "chunk_type": c["chunk_type"], "content": c["content"], "score": c["score"]} for c in chunks]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources}, ensure_ascii=False)}\n\n"
        #流式结束标记
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),#传入异步生成器，持续产出 SSE 消息；
        media_type="text/event-stream",#标准 SSE MIME 类型，浏览器识别为长连接；
        headers={
            "Cache-Control": "no-cache",#禁止浏览器缓存流式消息
            "X-Accel-Buffering": "no",#关闭 Nginx 反向代理缓冲区，否则文字会攒一堆再一次性下发，失去打字机效果。
        }
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "本草纲目 RAG 问答系统", "version": "3.0", "agent": "LangGraph"}


INTENT_LABEL_MAP = {
    "herb_query": "药材查询",
    "symptom_query": "病症问诊",
    "out_of_domain": "领域外问题",
}


def build_result(state: dict) -> QueryResult:
    """将 Agent 返回的 state 转为统一的 Pydantic 响应模型"""
    herb_names = state.get("herb_names") or []
    return QueryResult(
        query=state["query"],
        intent=state["intent"],
        intent_label=INTENT_LABEL_MAP.get(state["intent"], state["intent"]),
        herb_name="、".join(herb_names) if herb_names else None,
        sub_intent=state.get("sub_intent"),
        chunks=[ChunkItem(**c) for c in state["chunks"]],
        answer=state["answer"],
        total_chunks=len(state["chunks"]),
    )


@app.post("/api/query", response_model=QueryResult)
async def api_query(body: QueryRequest):
    """JSON 问答接口（用于 /docs 文档展示及第三方集成）"""
    state = run_query(body.q.strip())
    return build_result(state)


if __name__ == "__main__":
    #astAPI 配套 ASGI 异步 web 服务器；
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7862)
