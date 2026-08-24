"""
步骤二分块脚本：字段映射到语义 Chunk（A/B/C/D）
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import PROCESSED_DIR

def build_chunk_a(herb:dict) -> str:
    """ChunkA：释名 + 外形形态 + 生长环境（集解）"""
    parts = []
    if herb.get("释名"):
        parts.append("[释名]\n" + "\n".join(herb["释名"]))
    if herb.get("集解"):
        parts.append("[集解·形态与产地]\n" + "\n".join(herb["集解"]))
    return "\n\n".join(parts)

def build_chunk_b(herb:dict) -> str:
    """ChunkB：气味 + 毒性 + 归经 + 修治"""
    parts = []
    if herb.get("气味"):
        parts.append("[气味]" + "、".join(herb["气味"]))
    if herb.get("气味补充"):
        parts.append("[气味补充]\n" + "\n".join(herb["气味补充"]))
    if herb.get("修治"):
        parts.append("[修治]\n" + "\n".join(herb["修治"]))
    return "\n\n".join(parts)

def build_chunk_c(herb:dict) -> str:
    """ChunkC：主治病症 + 发明"""
    parts = []
    if herb.get("主治"):
        parts.append("[主治]\n" + "\n".join(herb["主治"]))
    if herb.get("发明"):
        parts.append("[发明]\n" + "\n".join(herb["发明"]))
    return "\n\n".join(parts)

def build_chunk_d(herb:dict) -> str:
    """ChunkD：附方 + 配伍 + 煎煮用法"""
    if not herb.get("附方"):
        return ""
    lines = ["附方"]
    for fang in herb["附方"]:
        name = fang.get("名称", "")
        method = fang.get("方法", "")
        # 药方名称、药方用法都不为空才拼接存入 lines 列表
        if name and method:
            lines.append(f"{name}: {method}")
    return "\n".join(lines)

def chunk_herb(herb:dict) -> list[dict]:
    """将一条药材记录拆分为多个 Chunk"""
    chunks = []
    #公共基础元数据 base_meta
    base_meta = {
        "herb_name": herb.get("名字", ""),
        "source": herb.get("出自", ""),
        "category": herb["来源"]["部"],
        "sub_category": herb["来源"].get("类", ""),
        "aliases": herb.get("別称", []),
    }
    # ChunkA **base_meta字典解包
    content_a = build_chunk_a(herb)
    if content_a.strip():
        chunks.append({**base_meta, "chunk_type":"A_释名形态", "content": content_a })
    #ChunkB
    content_b = build_chunk_b(herb)
    if content_b.strip():
        chunks.append({**base_meta,"chunk_type":"B_气味归经", "content": content_b })
    #ChunkC
    content_c = build_chunk_c(herb)
    if content_c.strip():
        chunks.append({**base_meta,"chunk_type":"C_主治发明", "content": content_c })
    #chunkD
    content_d = build_chunk_d(herb)
    if content_d.strip():
        chunks.append({**base_meta,"chunk_type":"D_附方配伍", "content": content_d })

    return chunks

def main():
    print("=" * 50)
    print("分块处理：字段 → Chunk A/B/C/D 映射")
    print("=" * 50)

    # 加载清洗后的数据
    input_path = os.path.join(PROCESSED_DIR, "cleaned_herbs.json")
    with open(input_path, "r", encoding="utf-8") as f:
        herbs = json.load(f)
    print(f"加载 {len(herbs)} 条药材")

    #分块
    all_chunks = []
    empty_herb_count = 0
    for herb in herbs:
        chunks = chunk_herb(herb)
        if not chunks:
            empty_herb_count += 1
            continue
        all_chunks.extend(chunks)

    print(f"生成 {len(all_chunks)} 个 Chunk")
    print(f"空条目标记：{empty_herb_count} 条（无有效内容）")

    # 统计分布
    from collections import Counter
    type_dist = Counter(c["chunk_type"] for c in all_chunks)
    print("\nChunk 类型分布：")
    for t, count in sorted(type_dist.items()):
        print(f"  {t}: {count}")
    #写入
    output_path = os.path.join(PROCESSED_DIR, "chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        print(f"\n输出文件：{output_path}")

    # 样本
    print("\n--- 样本 Chunk ---")
    for c in all_chunks[:4]:
        print(f"\n[{c['herb_name']}] {c['chunk_type']}")
        print(c["content"][:200] + "...")

    print("\n分块完成！")

if __name__ == "__main__":
    main()

