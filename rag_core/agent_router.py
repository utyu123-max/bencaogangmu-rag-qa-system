"""
意图识别 Agent：区分「药材查询」和「病症问诊」，并识别药材查询的子意图
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import  DATA_DIR

SUB_INTENT_KEYWORDS = {
    "alias":    {"别名", "别称", "又叫", "也叫", "俗称", "外号", "小名"},
    "morph":    {"长什么样", "形态", "样子", "产地", "外观", "外形", "生长", "在哪里", "长在"},
    "taste":    {"气味", "味道", "毒性", "归经", "性味", "有毒", "无毒", "什么味"},
    "treatment":{"主治", "功效", "治什么", "作用", "能治", "治什么病", "功能","疗效"},
    "recipe":   {"附方", "方子", "配伍", "怎么用", "用法", "搭配", "药方", "配方"},
    "taboo":    {"禁忌", "注意", "不能", "副作用", "慎用", "忌什么"},
}


# 连接词：查询中含这些词时，即使只命中一个子意图也可能有未识别的方面，直接走全量更稳
JOIN_WORDS = {"还有", "以及", "和", "并", "也", "又", "同时"}


def detect_sub_intent(query: str) -> list[str] | None:
    """
    检测药材查询的子意图，返回匹配的子意图列表（可多个，如 ['alias', 'treatment']）。
    返回 None 表示全量查询。
    """
    query_clean = query.strip()
    matched = []
    for intent, keywords in SUB_INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in query_clean:
                if intent not in matched:
                    matched.append(intent)
                break  # 一个意图命中一个关键词即可，继续查下一个意图
    if not matched:
        return None
    # 含连接词但只命中单一子意图 → 可能还有未覆盖的方面，直接全量
    if len(matched) == 1 and any(j in query_clean for j in JOIN_WORDS):
        return None
    return matched


# 子意图 → 对应的 Chunk 类型
# 子意图 → 对应的 Chunk 类型（None/全量已由 resolve_chunk_types 统一处理）
SUB_INTENT_CHUNKS = {
    "alias":     ["A_释名形态"],
    "morph":     ["A_释名形态"],
    "taste":     ["B_气味归经"],
    "treatment": ["C_主治发明"],
    "recipe":    ["D_附方配伍"],
    "taboo":     ["B_气味归经"],
}

ALL_CHUNK_TYPES = ["A_释名形态", "B_气味归经", "C_主治发明", "D_附方配伍"]


def resolve_chunk_types(sub_intents: list[str] | None) -> list[str]:
    """
    将子意图列表映射为要检索的 Chunk 类型列表（合并去重）。
    None 或空 → 全量 ABCD。
    """
    if not sub_intents:
        return ALL_CHUNK_TYPES
    types = []
    for s in sub_intents:
        for t in SUB_INTENT_CHUNKS.get(s, []):
            if t not in types:
                types.append(t)
    return types or ALL_CHUNK_TYPES


class IntentRouter:
    """意图分类"""

    # 高频生活用词黑名单：这些词虽然在别名表里，但不应作为药材名匹配
    _COMMON_WORDS_BLACKLIST = {
        "月经", "月经不调",
    }

    def __init__(self):
        alias_path = os.path.join(DATA_DIR, "herb_alias.json")
        with open(alias_path, "r", encoding="utf-8") as f:
            #加载别名映射字典，key别名，value标准药材名
            self.alias_map = json.load(f)
        #创建集合，先放入所有别名；使用 set 是为了自动去重，快速查找。
        self.all_herb_names = set(self.alias_map.keys())
        #遍历标准药材名，区分字符串 / 列表格式，把所有标准加入药材名称集合
        for v in self.alias_map.values():
            if isinstance(v, str):
                self.all_herb_names.add(v)
            elif isinstance(v, list):
                self.all_herb_names.update(v)

        print(f"IntentRouter 初始化: 别名 {len(self.alias_map)} + 全部药材 {len(self.all_herb_names)}")

    def quick_match(self, query: str) -> list[str]:
        """快速别名匹配，返回查询中命中的所有药材名（去重，支持跨药并列查询）"""
        matched = []
        for name in sorted(self.all_herb_names, key=len, reverse=True):
            # 跳过单字别名（"金""银"等误匹配率极高）
            if len(name) < 2:
                continue
            if name in query:
                # 黑名单过滤：不把生活用词当成药材名
                if name in self._COMMON_WORDS_BLACKLIST:
                    continue
                if name not in matched:
                    matched.append(name)
        return matched

    def classify(self, query: str) -> tuple[str, list[str], list[str] | None]:
        """
        意图分类
        Returns:
            (intent, herb_names, sub_intent) #意图, 命中的药材名列表, 子意图列表
            intent: "herb_query" | "symptom_query" | "out_of_domain"

        """
        matched = self.quick_match(query)

        if matched:
            sub = detect_sub_intent(query)
            return "herb_query", matched, sub

        # 未命中别名 → 判断是否在中医学/本草纲目领域内
        if not self.is_tcm_related(query):
            return "out_of_domain", [], None
        #找不到药材名，但属于中医领域 → 判断为症状咨询
        return "symptom_query", [], None

    def is_tcm_related(self, query: str) -> bool:
        """快速判断是否与中医药/本草纲目相关"""
        # 命中药材名 → 肯定相关
        if self.quick_match(query):
            return True
        # 关键词列表（去掉单字歧义词：气、热、寒、虚等）
        tcm_kw = [
            "药", "医", "病", "症", "痛", "咳", "痰", "毒", "方",
            "汤", "丸", "散", "膏", "丹", "脉", "经", "络",
            "草", "花", "叶", "根", "茎", "皮", "石", "虫",
            "伤", "疮", "痈", "肿", "痒", "痹", "痿",
            "头晕", "头痛", "失眠", "腹泻", "便秘", "胸闷", "心悸",
            "咳嗽", "发热", "恶寒", "咽痛", "鼻塞", "出汗", "乏力",
            "中医", "中药", "本草", "神农", "黄帝", "伤寒",
            "金匮", "千金", "本草纲目", "李时珍", "伤寒论",
            "归经", "性味", "主治", "功效", "附方", "配伍",
            # 补充症状关键词（修复评估漏判）
            "腰膝", "酸软", "胃胀", "消化不良", "积食", "没胃口",
            "食欲", "反酸", "烧心", "嗳气", "打嗝", "胀气",
            "调理", "怎么治", "吃什么药", "用什么药", "怎么解决",
        ]
        # 短词需命中2个以上，长词(≥2字)1个即可
        hits = sum(1 for kw in tcm_kw if kw in query)
        long = sum(1 for kw in tcm_kw if len(kw) >= 2 and kw in query)
        return hits >= 2 or long >= 1


_router = None

def get_router() -> IntentRouter:
    global _router
    if _router is None:
        _router = IntentRouter()
    return _router
