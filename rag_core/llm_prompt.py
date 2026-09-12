"""
领域 Prompt 模板 + LLM 生成模块
"""
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import DASHSCOPE_API_KEY, LLM_MODEL
from dashscope import Generation


def strip_markdown(text: str) -> str:
    """清洗模型输出的 markdown 格式，转为纯文本口语风格"""
    # 去掉 ### 标题标记，保留文字
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # 去掉 ** 加粗
    text = text.replace('**', '')
    # 去掉 * 斜体（但要保留句中正常使用的 *）
    text = re.sub(r'^\*\s+', '', text, flags=re.MULTILINE)
    # 去掉列表符号 - ■ ◆ >
    text = re.sub(r'^[-■◆>]\s+', '', text, flags=re.MULTILINE)
    # 去掉【片段N】引用
    text = re.sub(r'【片段\d+】', '', text)
    # 去掉 --- 分隔线
    text = re.sub(r'\n---+\n', '\n\n', text)
    # 去掉 注：开头的行及其后续（模型加的注释）
    text = re.sub(r'\n> 注：.*?(\n\n|\n$)', '\n', text, flags=re.DOTALL)
    # 压缩多余空行
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def strip_compare_section(text: str) -> str:
    """兜底清洗：用户未主动要求对比时，移除模型自行追加的"对比说明"段落"""
    text = re.sub(r'^\s*对比说明\s*[:：]?.*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _clean_stream_chunk(text: str) -> str:
    """
    流式分片清洗：去掉 markdown 标记，但**必须保留换行和空白**。
    注意不能用 strip_markdown()——它末尾会 .strip()，会把分片开头的 "\n\n" 吃掉，
    导致上一段的结尾和下一段的表头【药材名】粘成一行。
    """
    text = text.replace('**', '')
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[-■◆>]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'【片段\d+】', '', text)
    return text


def _apply_name_map(text: str, rename_map: dict[str, str] | None) -> str:
    """把【古籍标准名】换成【用户询问的药材名】，如【忍冬】→【金银花】"""
    if not text or not rename_map:
        return text
    for std, user in rename_map.items():
        if std != user:
            text = text.replace(f"【{std}】", f"【{user}】")
    return text


def build_display_name_map(herb_names: list[str] | None) -> dict[str, str]:
    """
    构建「古籍标准名 → 用户询问名」映射，用于分段表头。
    用户问"金银花"，古籍 chunk 里写的是"忍冬"，表头要按用户说法显示【金银花】。
    """
    if not herb_names:
        return {}
    try:
        from rag_core.service import _to_standard_name  # 延迟导入，避免模块循环依赖
    except Exception:
        return {}
    mapping: dict[str, str] = {}
    for h in herb_names:
        try:
            std = _to_standard_name(h)
        except Exception:
            continue
        for name in str(std).split():
            if name and name != h:
                mapping[name] = h
    return mapping

# ====== 医疗免责声明 ======
MEDICAL_DISCLAIMER = "\n\n温馨提示：以上内容仅为明代《本草纲目》古籍文献记载，不构成任何医疗诊断或用药建议。身体不适请到正规医疗机构就诊，切勿自行抓药。"

# ====== 高危药材 ======
TOXIC_HERBS = {"附子", "乌头", "砒石", "雄黄", "半夏", "巴豆", "大戟", "芫花", "甘遂", "藜芦", "曼陀罗", "钩吻", "莨菪", "狼毒", "商陆"}


def check_toxic_warning(herb_names: list[str] | str | None) -> str:
    """仅当用户查询的目标药材本身有毒时才警告（支持多药材）"""
    if not herb_names:
        return ""
    if isinstance(herb_names, str):
        herb_names = [herb_names]
    toxic_hits = [h for h in herb_names if h in TOXIC_HERBS]
    if toxic_hits:
        names = "、".join(toxic_hits)
        return f"\n\n安全提醒：古籍记载「{names}」有一定毒性，须在专业医师指导下使用，严禁自行尝试！"
    return ""


# ====== 核心输出格式约束 ======
FORMAT_RULES = """
【输出要求】
你是专业的中医药文献助手，输出风格要像百科条目一样简洁、严谨、信息密集。每句话都要有信息量，不要说废话、不要寒暄、不要"哎呀""可太有意思了"这种口语感叹。

具体格式：
- 用纯文字分段，不要 Markdown 符号（不用 # ** - ■ ◆ 等）
- 每段开头用中文冒号标注主题，比如"别名：""形态：""气味：""主治：""附方：""禁忌："
- 罗列信息用顿号或分号紧凑连接，不要逐条分项
- 只输出原文记载的关键信息，用现代文精炼总结，不照搬文言文
- 不要出现【片段1】等内部编号，出处直接写"《伤寒论》载："即可"""

#药材查询
HERB_QUERY_PROMPT = """{format_rules}

请根据以下《本草纲目》原文，用简洁专业的百科条目风格输出这味药材的摘要：

原文：
{context}

用户查询：{query}

请覆盖以下要点（每段用中文冒号开头，紧凑罗列）：
- 别名：列出古籍记载的主要别名
- 形态产地：外形特征和主要产地
- 气味归经：性味、毒性、归经信息
- 主治：主要功效和治疗范围
- 代表附方：2-3 个代表性配伍及其用法，注明出处
- 使用禁忌：禁忌和注意事项

只输出原文记载的内容，信息不足处写"未载"。"""

#症状查询
SYMPTOM_QUERY_PROMPT = """{format_rules}

请根据以下《本草纲目》主治和附方原文，用简洁专业的风格提炼相关信息：

原文：
{context}

用户描述症状：{query}

请按以下结构输出（每段用中文冒号开头，紧凑罗列）：
- 相关草药：列出与症状相关的药材及各自主治功效
- 经典附方：代表性的配伍方剂及用法，注明古籍出处
- 适用说明：简要说明古籍记载的适用范围，注意古今病名差异

只输出原文记载的内容，禁止编造药方，禁止说"可治愈""建议服用"。"""


# 聚焦查询模板（用户只问某个具体方面）
FOCUS_PROMPT = """{format_rules}

用户查询了某味药材的具体方面，请根据以下原文**只输出用户关心的那部分信息**，不要输出其他方面。

原文：
{context}

用户查询：{query}

请针对用户的问题，用简洁专业的一句话或一小段回答。比如用户问"人参别名"，就只输出"别名：神草、人薓、黄参……"，不要附带形态、主治等其他内容。"""


# 用户主动要求"对比"的信号词
# 只有用户明确表达对比意图时，才允许输出对比说明；
# 默认的并列查询（如"甘草的别名和金银花的作用"）只逐药陈述，不做对比。
COMPARE_TRIGGER_WORDS = (
    "对比", "比较", "区别", "差别", "差异", "异同", "不同",
    "哪个更", "哪个好", "谁更", "相比", "比起来", "vs",
)

# 两种情况二选一注入，避免"对比说明"这个词同时出现在正反两条规则里让模型犯迷糊
COMPARE_RULE = ("- 对比说明（必须输出）：用户明确要求对比，请在分药材说明之后**另起一段**，"
                "以\"对比说明：\"开头，简要指出各药在功效/性质上的异同\n")
NO_COMPARE_RULE = ("- 用户没有要求对比，**禁止输出\"对比说明\"**，也不要评价各药的高下优劣，"
                   "只逐药陈述用户问到的信息")


def wants_comparison(query: str) -> bool:
    """判断用户是否明确提出了药材之间的对比需求"""
    q = (query or "").lower()
    return any(w in q for w in COMPARE_TRIGGER_WORDS)


# 多药材并列查询模板（用户同时问多味药材）
COMPARE_PROMPT = """{format_rules}

用户同时查询了多味药材，请根据以下《本草纲目》原文，**只针对用户问到的方面**，分别输出每味药材的相关信息。

原文：
{context}

用户查询：{query}

请按以下结构输出（每味药与用户问的方面一一对应，不要串行错位）：
- 分药材逐条说明：**每味药单独成段，段与段之间空一行**，段首用"【药材名】"开头
- 每味药只写用户问到的那味药的那个方面，问什么答什么
  例如用户问"金银花的别名和人参的功效"，就输出形如：
  【金银花】别名：……

  【人参】主治：……
- 不要罗列别名/形态/气味/主治/附方/禁忌等用户没问的字段
{name_rule}{extra_rule}- 只输出原文记载的内容，信息不足处写"未载"
- 不要在回答中混淆不同药材的信息，务必一一对应
- 只输出检索原文中出现过的药材，**不要编造或额外列举其他药材**
{no_compare_rule}"""


def build_name_rule(rename_map: dict[str, str] | None) -> str:
    """生成"分段标题用用户询问名"的规则文本（仅当用户用了别名提问时才有内容）"""
    if not rename_map:
        return ""
    items = "；".join(
        f"用户问「{user}」→ 标题写【{user}】（不要写成古籍正名「{std}」）"
        for std, user in rename_map.items()
    )
    return f"- 分段标题必须用**用户询问的药材名**，不要用古籍正名：{items}\n"


def build_context_text(chunks: list[dict]) -> str:
    """拼接上下文，去掉内部编号"""
    parts = []
    for chunk in chunks:
        parts.append(
            f"[药材：{chunk['herb_name']} | 类别：{chunk['chunk_type']}]\n{chunk['content']}"
        )
    return "\n\n---\n\n".join(parts)


def _select_template(query: str, intent: str,
                     herb_names: list[str] | None, sub_intent: list[str] | None):
    """统一的模板选择 + 规则注入，保证流式/非流式两条路径行为一致"""
    if intent == "herb_query" and herb_names and len(herb_names) >= 2:
        template = COMPARE_PROMPT  # 多药材并列查询
    elif intent == "herb_query" and sub_intent:
        template = FOCUS_PROMPT  # 聚焦查询
    elif intent == "herb_query":
        template = HERB_QUERY_PROMPT
    else:
        template = SYMPTOM_QUERY_PROMPT

    # 用户要求对比 → 强制输出对比段；否则明确禁止
    asked_compare = wants_comparison(query)
    rules = {
        "format_rules": FORMAT_RULES,
        "extra_rule": COMPARE_RULE if asked_compare else "",
        "no_compare_rule": "" if asked_compare else NO_COMPARE_RULE,
        # 分段标题用"用户询问的药材名"，而不是古籍正名（如问"金银花"不写"忍冬"）
        "name_rule": build_name_rule(build_display_name_map(herb_names)),
    }
    return template, rules


def generate_answer(query: str, chunks: list[dict],
                    intent: str, herb_names: list[str] | None = None, sub_intent: list[str] | None = None) -> str:
    """调用 LLM 生成回答"""
    context = build_context_text(chunks)

    template, rules = _select_template(query, intent, herb_names, sub_intent)
    prompt = template.format(context=context, query=query, **rules)

    try:
        resp = Generation.call(
            model=LLM_MODEL,
            api_key=DASHSCOPE_API_KEY,
            prompt=prompt,
        )
        if resp.status_code == 200:
            answer = resp.output["text"]
        else:
            answer = f"[模型调用失败: {resp.message}]"
    except Exception as e:
        answer = f"[模型调用异常: {str(e)}]"

    # 后处理：洗掉模型顽固输出的 markdown 格式
    answer = strip_markdown(answer)

    # 兜底：表头若仍写成古籍正名（【忍冬】），替换成用户询问的药材名（【金银花】）
    answer = _apply_name_map(answer, build_display_name_map(herb_names))

    # 兜底：用户没要求对比，就删掉模型自行追加的"对比说明"
    if not wants_comparison(query):
        answer = strip_compare_section(answer)

    # 追加安全提示
    answer += MEDICAL_DISCLAIMER

    # 仅当查询的药材本身有毒才警告
    toxic_names = herb_names if herb_names else [query.strip()]
    toxic_warning = check_toxic_warning(toxic_names)
    if toxic_warning:
        answer += toxic_warning

    return answer


def build_prompt_for_stream(query: str, chunks: list[dict],
                              intent: str, sub_intent: list[str] | None = None,
                              herb_names: list[str] | None = None) -> str:
    """构建 prompt（复用生成逻辑的模板选择），供流式调用"""
    context = build_context_text(chunks)

    template, rules = _select_template(query, intent, herb_names, sub_intent)
    return template.format(context=context, query=query, **rules)


def _marker_overlap_len(text: str, marker: str) -> int:
    """返回 text 末尾与 marker 前缀重合的长度（用于跨 chunk 匹配标记，避免截断半个标记）"""
    for k in range(min(len(marker) - 1, len(text)), 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


_HOLD_MAX = 40  # 表头"【"迟迟不闭合时的安全阀：超过这么多字符就直接吐出，避免卡住不输出


def _split_safe(pending: str, rename_map: dict[str, str] | None,
                watch_compare: bool) -> tuple[str, str]:
    """
    从缓冲区切出可以安全输出的部分，返回 (可输出文本, 继续缓冲的文本)。
    需要继续缓冲的两种情况：
    1. 末尾有未闭合的"【"（表头可能被拆到下一个分片，等闭合后再做名称替换）
    2. 末尾字符可能是"对比说明"标记的前缀（避免把一个标记拆开漏掉）
    """
    hold = 0
    last_open = pending.rfind("【")
    if last_open != -1 and pending.find("】", last_open) == -1:
        hold = len(pending) - last_open
    if watch_compare:
        hold = max(hold, _marker_overlap_len(pending, "对比说明"))
    if hold > _HOLD_MAX:  # 安全阀
        hold = 0
    if hold >= len(pending):
        return "", pending
    emit = pending[:len(pending) - hold]
    return _apply_name_map(emit, rename_map), pending[len(pending) - hold:]


def generate_stream(prompt: str, drop_compare: bool = False,
                    rename_map: dict[str, str] | None = None):
    """
    流式生成器：逐段 yield LLM 输出。
    - drop_compare=True（用户没主动要求对比）时，出现"对比说明"段落标记即截断
    - rename_map：把表头【古籍正名】替换成【用户询问名】，如【忍冬】→【金银花】
    分片会保留换行（不会把下一段的表头粘到上一段末尾），跨分片的表头会先缓冲再输出。
    """
    pending = ""
    stopped = False
    try:
        resp = Generation.call(
            model=LLM_MODEL,
            api_key=DASHSCOPE_API_KEY,
            prompt=prompt,
            stream=True,
            incremental_output=True, #增量输出，每一段只返回新增文字
        )
        for chunk in resp:
            if chunk.status_code != 200:
                if pending:
                    yield pending
                    pending = ""
                yield f"\n[错误: {chunk.message}]"
                break
            text = chunk.output.get("text", "")
            if not text:
                continue
            pending += _clean_stream_chunk(text)

            if drop_compare:
                idx = pending.find("对比说明")
                if idx != -1:  # 命中对比段标记，丢弃其后内容并结束
                    head = pending[:idx].rstrip().rstrip("*").rstrip()
                    head = _apply_name_map(head, rename_map)
                    if head:
                        yield head
                    stopped = True
                    pending = ""
                    break

            emit, pending = _split_safe(pending, rename_map, drop_compare)
            if emit:
                yield emit

        if not stopped and pending:  # 收尾：吐出缓冲区剩余内容
            yield pending
    except Exception as e:
        yield f"\n[异常: {str(e)}]"


def get_safety_suffix(herb_names: list[str] | str | None = None) -> str:
    """获取安全提示尾缀（支持多药材）"""
    suffix = MEDICAL_DISCLAIMER
    #传入有效药材名时，查询毒性库；若该药材有毒，拼接高危用药警告文本。
    if herb_names:
        toxic = check_toxic_warning(herb_names)
        if toxic:
            suffix += toxic
    return suffix
