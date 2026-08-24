"""
RAG 批量评估脚本：自动读取评测数据集，调用系统跑完所有问题，保存结果
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rag_core.agent_graph import run_query
from rag_core.retriever import get_retriever
from rag_core.agent_router import get_router, resolve_chunk_types


def main():
    eval_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "eval_data.json")
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "eval_results.json")
    #读取文件
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    print(f"加载 {len(eval_data)} 条评测数据\n")
    #存放答案的列表
    results = []
    #通过条数
    passed = 0

    for item in eval_data:
        query = item["query"]
        expected_intent = item["intent"]

        # 执行完整问答
        state = run_query(query)

        # 单独跑检索，拿到召回 Chunk
        router = get_router()
        retriever = get_retriever()
        intent, herb_names, sub_intent = router.classify(query)

        if intent == "herb_query":
            target = resolve_chunk_types(sub_intent)
            chunks = retriever.search(query, chunk_types=target)
        elif intent == "symptom_query":
            chunks = retriever.search(query, chunk_types=["C_主治发明", "D_附方配伍"])
        else:
            chunks = []

        # 判断意图分类是否正确
        intent_correct = (intent == expected_intent)
        if intent_correct:
            passed += 1

        results.append({
            "id": item["id"],
            "query": query,
            "expected_intent": expected_intent,
            "actual_intent": intent,
            "intent_correct": intent_correct,
            "herb_name": "、".join(herb_names) if herb_names else None,
            "sub_intent": sub_intent,
            "answer": state["answer"][:500],            "retrieved_chunks": [
                {
                    "herb_name": c["herb_name"],
                    "chunk_type": c["chunk_type"],
                    "score": c["score"],
                    "content": c["content"][:300],
                }
                for c in chunks[:5]
            ],
            "chunks_count": len(chunks),
        })

        status = "√" if intent_correct else "×"
        print(f"[{item['id']}/{len(eval_data)}] {status} {query} → {intent}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*40}")
    print(f"评估完成！")
    print(f"意图分类准确率: {passed}/{len(eval_data)} = {passed/len(eval_data)*100:.1f}%")
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
