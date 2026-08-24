FROM python:3.12-slim

WORKDIR /app

# 安装依赖（利用 Docker 缓存层）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码（不含 .env、vector_db 等运行时挂载的数据）
COPY app.py config.py ./
COPY rag_core/ rag_core/
COPY data/ data/
COPY templates/ templates/

# 运行端口
EXPOSE 7862

# 启动命令：uvicorn 运行 FastAPI，--host 0.0.0.0 允许外部访问
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7862"]
