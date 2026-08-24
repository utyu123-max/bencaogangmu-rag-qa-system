"""
LLM-as-Judge 评估脚本：用大模型对回答质量打分
"""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dashscope import Generation
from config import DASHSCOPE_API_KEY


def judge_answer(query: str, answer: str, chunks_text: str) -> float:
    """用大模型评估单条回答的质量"""

    # 截取过长的回答和原文，避免超 token
    answer_short = answer[:800] if answer else ""
    chunks_short = chunks_text[:1500] if chunks_text else "（未检索到古籍原文）"

    prompt = f"""你是一个严格的 RAG 评估助手，请根据用户问题、检索到的古籍原文和 AI 回答进行评分。

用户问题：{query}

检索到的古籍原文：
{chunks_short}

AI 回答：{answer_short}

请从以下三个维度评分，每个维度整数分，最后输出总分（0-10）：

1. 准确性（0-4分）：AI 回答中的信息是否正确，是否与古籍原文一致
2. 完整性（0-3分）：是否覆盖了古籍原文中与该问题相关的关键信息
3. 忠实度（0-3分）：回答是否严格基于检索到的古籍原文，没有编造原文中没有的内容

请直接输出总分数字（如 8），不要输出其他内容。"""

    try:
        resp = Generation.call(
            model="qwen-plus",
            api_key=DASHSCOPE_API_KEY,
            prompt=prompt,
        )
        if resp.status_code == 200:
            text = resp.output["text"].strip()
            # 提取数字
            import re
            nums = re.findall(r"\d+", text)
            if nums:
                score = float(nums[0])
                return min(score, 10.0)
        return 0.0
    except Exception as e:
        print(f"judge 出错: {e}")
        return 0.0


def main():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

    # 加载评测结果（含 query、answer、actual_intent）
    results_path = os.path.join(data_dir, "eval_results.json")
    with open(results_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    # 加载原始评测数据（含 ground_truth）
    eval_path = os.path.join(data_dir, "eval_data.json")
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # 按 id 合并 ground_truth
    gt_map = {item["id"]: item["ground_truth"] for item in eval_data}

    print(f"开始 LLM-as-Judge 评估，共 {len(results)} 条\n")

    scores = []
    score_details = []

    for i, item in enumerate(results):
        # 拼接召回的 Chunk 原文（带药材名和类型，让 Judge 看到依据）
        chunks_list = item.get("retrieved_chunks", [])
        if chunks_list:
            chunks_lines = []
            for c in chunks_list:
                herb = c.get("herb_name", "?")
                ctype = c.get("chunk_type", "?")
                content = c.get("content", "")
                chunks_lines.append(f"[{herb} · {ctype}] {content}")
            chunks_text = "\n\n".join(chunks_lines)
        else:
            chunks_text = ""

        score = judge_answer(
            item["query"],
            item.get("answer", ""),
            chunks_text,
        )
        scores.append(score)
        score_details.append({
            "id": item["id"],
            "query": item["query"],
            "intent": item["actual_intent"],
            "score": score,
        })

        bar = "▓" * int(score) + "░" * (10 - int(score))
        print(f"[{i+1:02d}/{len(results)}] {item['query'][:18]:20s} {score:4.1f}/10 {bar}")

    # 统计
    avg = sum(scores) / len(scores) if scores else 0
    pass_8 = sum(1 for s in scores if s >= 8)
    pass_6 = sum(1 for s in scores if s >= 6)
    fail = sum(1 for s in scores if s < 6)

    print(f"\n{'='*45}")
    print(f"  总条数:    {len(scores)}")
    print(f"  平均分:    {avg:.1f}/10")
    print(f"  优秀(≥8分): {pass_8} 条 ({pass_8/len(scores)*100:.0f}%)")
    print(f"  合格(≥6分): {pass_6} 条 ({pass_6/len(scores)*100:.0f}%)")
    print(f"  不及格(<6): {fail} 条 ({fail/len(scores)*100:.0f}%)")

    # 输出明细
    detail_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "judge_scores.json")
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(score_details, f, ensure_ascii=False, indent=2)
    print(f"\n评分明细已保存: {detail_path}")


if __name__ == "__main__":
    main()
