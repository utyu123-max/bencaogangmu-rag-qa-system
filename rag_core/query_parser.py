"""
LLM 查询结构化解析（L3）：把"药材+意图"从自然语言中拆解出来并配对
示例："金银花别名和甘草功效" → [{"herb": "金银花", "sub_intent": "alias"}, {"herb": "甘草", "sub_intent": "treatment"}]
"""
import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import DASHSCOPE_API_KEY, LLM_MODEL
from dashscope import Generation

# 子意图关键词（与 agent_router 保持一致，用于 LLM 输出的二次校验）
INTENT_LABELS = {
    "alias": "别名/别称",
    "morph": "形态/产地/外观",
    "taste": "气味/味道/毒性/归经",
    "treatment": "主治/功效/作用",
    "recipe": "附方/配伍/用法",
    "taboo": "禁忌/副作用",
}

PARSE_PROMPT = """你是中医古籍问答系统的查询解析器。请把用户查询解析为"药材-子意图"配对列表。

子意图类型（仅限以下六种之一，也可为 null 表示未指定方面）：
- alias：问别名/别称/又叫什么
- morph：问形态/样子/产地/外观/长什么样
- taste：问气味/味道/毒性/归经/性味
- treatment：问主治/功效/作用/疗效/治什么
- recipe：问附方/方子/配伍/怎么用/用法
- taboo：问禁忌/注意/副作用/不能吃

规则：
1. 识别查询中提到的每味药材（用常见名，如"金银花"）
2. 独立判断每味药材的子意图，**不要让前面的判断锚定影响后面的**
3. 严格按"该药名 + 该药名附近的方面词"配对，不要把其他药的方面词归过来
4. 只输出 JSON 数组，不要任何其他文字

示例：
输入：金银花别名和甘草功效
输出：[{"herb": "金银花", "sub_intent": "alias"}, {"herb": "甘草", "sub_intent": "treatment"}]

输入：甘草和金银花功效
输出：[{"herb": "甘草", "sub_intent": "treatment"}, {"herb": "金银花", "sub_intent": "treatment"}]

输入：甘草别名和金银花的作用
输出：[{"herb": "甘草", "sub_intent": "alias"}, {"herb": "金银花", "sub_intent": "treatment"}]

输入：人参有什么禁忌
输出：[{"herb": "人参", "sub_intent": "taboo"}]

输入：__QUERY__
输出："""


def parse_query_structured(query: str, herb_names: list[str]) -> list[dict]:
    """
    用 LLM 解析查询为结构化配对列表。
    解析失败或结果异常时，降级为规则笛卡尔积（herbs × 子意图）。
    LLM 输出与全局子意图集合不一致时，用规则二次校验修正。
    """
    # 单药材直接返回，不需要 LLM
    if len(herb_names) <= 1:
        return [{"herb": h, "sub_intent": None} for h in herb_names]

    items = None
    try:
        resp = Generation.call(
            model=LLM_MODEL,
            api_key=DASHSCOPE_API_KEY,
            prompt=PARSE_PROMPT.replace("__QUERY__", query),  # 用 replace 替代 format，避免 JSON 大括号冲突
        )
        if resp.status_code == 200:
            items = _extract_json(resp.output["text"])
            if items:
                # 过滤：只保留与识别到的药材相关的项，且子意图合法
                valid = []
                for it in items:
                    herb = it.get("herb")
                    # 用 isinstance 判断而非 str() 转换，避免 herb=null 变成 "None" 字符串漏网
                    if not isinstance(herb, str) or len(herb.strip()) < 2:
                        continue
                    sub = it.get("sub_intent")
                    if sub is not None and sub not in INTENT_LABELS:
                        continue
                    valid.append({"herb": herb.strip(), "sub_intent": sub})
                if valid:
                    items = valid
                else:
                    items = None
        else:
            print(f"[WARN] LLM 解析调用失败: status={resp.status_code} msg={getattr(resp, 'message', '')}", flush=True)
    except Exception as e:
        print(f"[WARN] LLM 解析调用异常: {type(e).__name__}: {e}", flush=True)

    # 规则二次校验：检查 LLM 输出是否漏掉了全局识别出的某个子意图
    items = _validate_sub_intents(items, query, herb_names) or items
    if items:
        return items

    # 降级：规则笛卡尔积
    return _fallback_cartesian(herb_names)


def _validate_sub_intents(
    items: list[dict] | None,
    query: str,
    herb_names: list[str],
) -> list[dict] | None:
    """
    规则二次校验：如果 LLM 输出的 sub_intent 集合 ⊊ 全局识别的子意图集合
    （比如全局识别出 [alias, treatment]，LLM 只输出 [alias, alias]），
    则对缺失的子意图按"距离最近药材"的原则补充进去。
    """
    if not items:
        return items

    # 用同一套关键词规则检测全局子意图
    from rag_core.agent_router import detect_sub_intent
    global_subs = detect_sub_intent(query)
    if not global_subs:
        return items

    llm_subs = {it.get("sub_intent") for it in items if it.get("sub_intent")}
    missing = [s for s in global_subs if s not in llm_subs]

    if not missing:
        return items

    # LLM 漏掉某些子意图 → 给缺失的意图找到 query 中最靠近的药材（按字符位置）
    for sub in missing:
        # 在 query 中找该子意图关键词第一次出现的位置
        sub_kw = _find_sub_intent_keyword(query, sub)
        if sub_kw is None:
            continue
        kw_pos = query.find(sub_kw)
        # 找离 kw_pos 最近的药材
        nearest_herb = min(
            herb_names,
            key=lambda h: abs(query.find(h) - kw_pos) if query.find(h) >= 0 else 1e9,
        )
        # 给 nearest_herb 补充这个子意图（如果没有重复）
        existing = [it for it in items if it["herb"] == nearest_herb]
        if existing and existing[0].get("sub_intent") is None:
            # 已有同药材条目 → 用现有条目但加上 missing sub
             existing[0]["sub_intent"] = sub
        else:
            # 已经在某条记录里 → 在该药材上追加一条
            items.append({"herb": nearest_herb, "sub_intent": sub})

    return items


def _find_sub_intent_keyword(query: str, sub_intent: str) -> str | None:
    """找到 query 中属于某子意图的第一个关键词"""
    KEYWORDS = {
        "alias":     ["别名", "别称", "又叫", "俗称", "外号"],
        "morph":     ["长什么样", "形态", "样子", "产地", "外观", "外形", "生长", "在哪里", "长在"],
        "taste":     ["气味", "味道", "毒性", "归经", "性味", "有毒", "无毒"],
        "treatment": ["主治", "功效", "治什么", "作用", "能治", "疗效", "功能"],
        "recipe":    ["附方", "方子", "配伍", "怎么用", "用法", "搭配", "药方", "配方"],
        "taboo":     ["禁忌", "注意", "副作用", "慎用", "忌什么"],
    }
    for kw in KEYWORDS.get(sub_intent, []):
        if kw in query:
            return kw
    return None


def _extract_json(text: str) -> list | None:
    """从 LLM 输出中提取 JSON 数组"""
    try:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        print(f"[WARN] 没找到 JSON: {text[:200]}", flush=True)
    except Exception as e:
        print(f"[WARN] JSON 解析失败: {e}, text: {text[:200]}", flush=True)
    return None


def _fallback_cartesian(herb_names: list[str]) -> list[dict]:
    """降级方案：药材 × 全部子意图 笛卡尔积（每个药对应所有方面）"""
    items = []
    for h in herb_names:
        items.append({"herb": h, "sub_intent": None})  # None 表示全量查该药
    return items
