# 本草纲目古籍 RAG 问答系统

基于 **RAG（检索增强生成）** 架构的《本草纲目》智能问答系统。覆盖 **1600+ 味药材、1 万余条附方**，支持药材查询、病症问诊、多药材复合查询（L3），并提供流式输出与检索溯源。

## ✨ 核心能力

| 能力 | 说明 |
|------|------|
| 🪴 药材查询 | 别名 / 形态 / 气味 / 主治 / 附方 / 禁忌 六维子意图路由 |
| 🩺 病症问诊 | "咳嗽痰多吃什么" → 跨药材召回主治 + 附方 |
| 🔀 多药材复合查询 | "金银花别名和甘草功效" → LLM 拆解为「药材-意图」配对（L3） |
| 🚧 领域外拒答 | 自动识别非中医问题并拦截，不浪费检索与生成 |
| ⚠️ 安全层 | 医疗免责声明 + 高危药材（附子/砒石等）毒性预警 |
| ⚡ 流式输出 | SSE 打字机效果，边生成边推送 |
| 📚 检索溯源 | 回答底部展示引用的古籍原文片段 |

## 🏗️ 系统架构

```
用户查询
   │
   ▼
┌─ 意图路由（规则：别名词典 + 中医关键词库）────────┐
│  herb_query（药材）/ symptom_query（症状）/ out_of_domain（拒答）│
└──────────────┬───────────────────────────┘
               ▼
┌─ 混合检索（HybridRetriever）───────────────────┐
│  BM25 稀疏检索 ─┐                              │
│                 ├→ RRF 融合 → 类型过滤 → Cross-Encoder 重排 → Top 5 │
│  向量稠密检索 ──┘（text-embedding-v3）         │
└──────────────┬───────────────────────────┘
               ▼
┌─ 生成（qwen-plus + 领域 Prompt 模板）──────────┐
│  聚焦模板 / 全量模板 / 症状模板 / 多药材并列模板  │
└──────────────┬───────────────────────────┘
               ▼
   SSE 流式输出 + 溯源 + 安全提示
```

## 📁 项目结构

```
herb_rag_2/
├── app.py                    # FastAPI 入口（同步 + SSE 流式接口）
├── config.py                 # 全局配置（API Key / 检索参数 / 路径）
├── schemas.py                # Pydantic 响应模型
├── rag_core/
│   ├── agent_router.py       # 意图路由（三类意图 + 六种子意图）
│   ├── agent_graph.py        # LangGraph 编排（classify→retrieve→generate）
│   ├── retriever.py          # 混合检索（BM25+向量→RRF→重排）
│   ├── query_parser.py       # LLM 查询结构化拆解（L3 多药材）
│   ├── service.py            # 分类+检索公共服务层
│   └── llm_prompt.py         # Prompt 模板 + 生成 + 安全提示
├── scripts/
│   ├── data_clean.py         # 数据清洗（OpenCC 繁转简 + 字段映射）
│   ├── chunk_split.py        # 语义分块（A/B/C/D 四类）
│   ├── build_alias.py        # 别名抽取
│   ├── build_vector.py       # 向量化入库（Chroma）
│   ├── rag_eval.py           # 评测（意图准确率）
│   └── llm_judge.py          # LLM-as-Judge 质量评估
├── data/                     # 数据（清洗结果 + 别名表 + 评测集）
├── templates/index.html      # 前端页面
└── vector_db/                # Chroma 向量库（可重建）
```

## 🚀 快速启动

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt
# 或 uv
uv sync
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY（阿里云百炼平台创建）
```

### 3. 构建向量库（首次运行）

```bash
python scripts/data_clean.py      # 数据清洗（繁转简 + 字段映射）
python scripts/chunk_split.py     # 语义分块
python scripts/build_alias.py     # 别名抽取
python scripts/build_vector.py    # 向量化入库
```

### 4. 启动服务

```bash
python app.py
# 或 Docker
docker compose up -d --build
```

访问 `http://localhost:7862`。

### 5. 评测

```bash
python scripts/rag_eval.py        # 意图识别准确率
python scripts/llm_judge.py       # 回答质量（LLM-as-Judge）
```

## 🔧 技术栈

| 组件 | 选型 |
|------|------|
| 后端框架 | FastAPI（异步 + SSE 流式）|
| Agent 编排 | LangGraph（状态图：classify→retrieve→generate）|
| 向量数据库 | ChromaDB（嵌入式本地持久化）|
| 向量模型 | text-embedding-v3（通义百炼）|
| 重排模型 | qwen3-rerank（Cross-Encoder）|
| 生成模型 | qwen-plus（通义百炼）|
| 稀疏检索 | rank_bm25（BM25Okapi）+ jieba 分词 |
| 数据清洗 | OpenCC（词级繁转简）|

## 📊 评估结果

- 意图识别准确率：**93.3%**（30 条评测集，覆盖三类意图 + 六种子意图）
- 回答质量：**7.0/10**（LLM-as-Judge 三维评分：准确性 0-4 + 完整性 0-3 + 忠实度 0-3）

## ⚠️ 免责声明

本项目仅为《本草纲目》古籍文献的检索与展示，输出内容不构成任何医疗诊断或用药建议。身体不适请到正规医疗机构就诊，切勿自行抓药。

## 🖥️ 系统运行图

![系统运行截图](assets/demo.png)

## 📄 License

本项目仅用于学习与研究，古籍原文为公版内容。
