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


# 多药材对比/并列查询模板（用户同时问多味药材）
COMPARE_PROMPT = """{format_rules}

用户同时查询了多味药材，请根据以下《本草纲目》原文，**只针对用户问到的方面**，分别输出每味药材的相关信息。

原文：
{context}

用户查询：{query}

请按以下结构输出：
- 分药材逐条说明（每味药一个段落，用"【药材名】"开头）
- 每味药只输出用户问题中涉及的那个方面（如用户问功效就只写功效），**不要罗列别名/形态/气味/主治/附方/禁忌等无关字段**
- 对比说明：如适用，简要指出各药在功效/性质上的异同
- 只输出原文记载的内容，信息不足处写"未载"
- 不要在回答中混淆不同药材的信息，务必一一对应
- 只输出检索原文中出现过的药材，**不要编造或额外列举其他药材**"""


def build_context_text(chunks: list[dict]) -> str:
    """拼接上下文，去掉内部编号"""
    parts = []
    for chunk in chunks:
        parts.append(
            f"[药材：{chunk['herb_name']} | 类别：{chunk['chunk_type']}]\n{chunk['content']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(query: str, chunks: list[dict],
                    intent: str, herb_names: list[str] | None = None, sub_intent: list[str] | None = None) -> str:
    """调用 LLM 生成回答"""
    context = build_context_text(chunks)

    if intent == "herb_query" and herb_names and len(herb_names) >= 2:
        template = COMPARE_PROMPT  # 多药材对比查询
    elif intent == "herb_query" and sub_intent:
        template = FOCUS_PROMPT  # 聚焦查询
    elif intent == "herb_query":
        template = HERB_QUERY_PROMPT
    else:
        template = SYMPTOM_QUERY_PROMPT

    prompt = template.format(
        format_rules=FORMAT_RULES,
        context=context,
        query=query,
    )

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

    if intent == "herb_query" and herb_names and len(herb_names) >= 2:
        template = COMPARE_PROMPT
    elif intent == "herb_query" and sub_intent:
        template = FOCUS_PROMPT
    elif intent == "herb_query":
        template = HERB_QUERY_PROMPT
    else:
        template = SYMPTOM_QUERY_PROMPT

    return template.format(
        format_rules=FORMAT_RULES,
        context=context,
        query=query
    )


def generate_stream(prompt: str):
    """流式生成器：逐段 yield LLM 输出"""
    try:
        resp = Generation.call(
            model=LLM_MODEL,
            api_key=DASHSCOPE_API_KEY,
            prompt=prompt,
            stream=True,
            incremental_output=True, #增量输出，每一段只返回新增文字
        )
        for chunk in resp:
            if chunk.status_code == 200:
                text = chunk.output.get("text", "")
                if text:
                    yield strip_markdown(text)
            else:
                yield f"\n[错误: {chunk.message}]"
                break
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
