"""
配置文件
"""
import os
from dotenv import load_dotenv

load_dotenv()

#百炼平台api_key
DASHSCOPE_API_KEY=os.getenv("DASHSCOPE_API_KEY")

#Embedding模型
EMBEDDING_MODEL="text-embedding-v3"

#LLM模型
LLM_MODEL="qwen-plus"

#向量数据库路径
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__),"vector_db")
#向量数据库集合名称
CHROMA_COLLECTION_NAME = "herb_rag"

#检索参数
VECTOR_TOP_K = 10       #稠密检索返回前10
BM25_TOP_K = 10         #稀疏检索返回top10
FUSION_TOP_K = 15       # RRF 粗排候选数返回top15
RERANK_TOP_K = 5        # Cross-Encoder 精排后最终返回数返回top5

#数据路径
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
## 结构化的 JSON 本草纲目源数据
RAW_JSON_DIR = os.path.join(DATA_DIR, "row", "JSON")
##数据管道处理后的输出目录，存放两个核心中间文件(cleaned_herbs.json,chucks_json)
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
##别名映射表。key=用户说的别名，value=标准药材名
ALIAS_FILE = os.path.join(DATA_DIR, "herb_alias.json")
##跟上面 PROCESSED_DIR 的 chunks.json 是同一个文件(作为单独常量暴露给其他模块直接引用)
CHUNKS_FILE = os.path.join(PROCESSED_DIR, "chunks.json")

