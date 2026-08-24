"""
步骤三别名映射构建脚本：从 JSON 数据自动抽取药材别名映射
"""
import json
import re
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import PROCESSED_DIR, DATA_DIR

def extract_core_alias(alias_text: str) -> str:
    """清洗别名字符串，去掉出处标注（如《别录》）"""
    # 去掉括号内容：蜜甘（《別錄》）→ 蜜甘
    alias = re.sub(r'[（(][^)）]*[)）]', '', alias_text).strip()
    # 去掉引号
    alias = alias.strip('"\'""''')
    return alias

def build_alias_map(herbs:list[dict]) -> dict:
    """构建 标准名→别名列表 的映射，同时构建 别名→标准名 的反向索引"""
    # 最终返回的核心映射字典
    alias_to_standard = {}

    for herb in herbs:
        name = herb.get("名字","")
        if not name:
            continue

        aliases = herb.get("别称",[])
        # 清洗后的有效别名数组
        raw_aliases = [extract_core_alias(a) for a in aliases if a.strip()]

        for alias in raw_aliases:
            # 过滤:别名不能空，且别名不能和标准名一样，无效单字名：如草，花
            if alias and alias != name and len(alias) > 1:
                # 如果该别名未出现过直接存入
                if alias not in alias_to_standard:
                    alias_to_standard[alias] = name
                elif isinstance(alias_to_standard[alias], str):
                    # 一个别名对应多个标准名时，转为列表
                    if alias_to_standard[alias] != name:
                        alias_to_standard[alias] = [alias_to_standard[alias], name]
                else:
                    # 如果对应的别名是列表，不在里面就追加
                    if name not in alias_to_standard[alias]:
                       alias_to_standard[alias].append(name)

    # 把所有标准药材名也加入映射（自身→自身），确保无别名的药材也能被识别
    for herb in herbs:
        name = herb.get("名字", "")
        if name and name not in alias_to_standard:
            alias_to_standard[name] = name

    # 统计
    single_count = sum(1 for v in alias_to_standard.values() if isinstance(v, str))
    multi_count = sum(1 for v in alias_to_standard.values() if isinstance(v, list))

    print(f"别名映射：共 {len(alias_to_standard)} 个别名")
    print(f"  一对一映射：{single_count} 个")
    print(f"  一对多映射（同名异药）：{multi_count} 个")

    return alias_to_standard

def main():
    print("=" * 50)
    print("构建别名映射表")
    print("=" * 50)
    input_path = os.path.join(PROCESSED_DIR, "cleaned_herbs.json")
    with open(input_path, "r", encoding="utf-8") as f:
        herbs = json.load(f)
    alias_map = build_alias_map(herbs)

    output_path = os.path.join(DATA_DIR, "herb_alias.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(alias_map, f, ensure_ascii=False, indent=2)

    print(f"\n输出文件：{output_path}")
    print("\n--- 样本 ---")
    for alias, std in list(alias_map.items())[:10]:
        print(f"  {alias} → {std}")

    print("\n别名映射构建完成！")

if __name__ == "__main__":
    main()