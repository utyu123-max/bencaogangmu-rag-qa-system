"""
步骤一:清洗数据繁体转简体
"""
import json
import os
import sys
#定位到根目录
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))
from config import RAW_JSON_DIR, PROCESSED_DIR
from opencc import OpenCC

def load_all_json_files(json_dir:str) ->list[dict]:
    """加载目录下所有 JSON 文件，合并为一个药材列表"""
    all_herbs = []
    # 循环遍历文件夹内所有文件,进行升序排序，保证读取文件顺序固定
    for f_name in sorted(os.listdir(json_dir)):
        # 过滤文件模板文件和不是json文件都会被过滤掉
        if f_name == "template.json" or not f_name.endswith(".json"):
            continue
        #拼接完整路径
        f_path = os.path.join(json_dir, f_name)
        with open(f_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            all_herbs.extend(data)
    return all_herbs

def convert_t2s(text:str,cc:OpenCC)->str:
    """繁体转简体处理None值和空值 """
    if not text:
        return ""
    return cc.convert(text)

def clean_herb_entry(entry:dict,cc:OpenCC)->dict:
    """清洗单条药材记录：繁转简 + 去空字"""
    cleaned = {}
    #基本信息繁转简
    for key in ["名字","出自"]:
        cleaned[key] = convert_t2s(entry.get(key,""),cc)
    #来源信息嵌套
    source = entry.get("來源",{}).get("本草綱目",{})
    cleaned["来源"] = {
        "部": convert_t2s(source.get("部", ""), cc),
        "卷": convert_t2s(str(source.get("卷", "")), cc),
        "类": convert_t2s(source.get("类", ""), cc),
    }
    # 多文本列表字段：逐项转简
    field_map = {"別稱": "别称", "釋名": "释名", "發明": "发明"}
    for key in ["別稱", "釋名", "集解", "修治", "主治", "發明"]:
        #如果 key 在 field_map 中存在，返回对应简体名
        clean_key = field_map.get(key, key)  # 映射后的简体 key
        if key in entry and entry[key]:
            cleaned[clean_key] = [convert_t2s(item, cc) for item in entry[key]]
        else:
            cleaned[clean_key] = []
    #气味
    if "氣味" in entry and entry["氣味"]:
        cleaned["气味"] = [convert_t2s(item, cc) for item in entry["氣味"]]
    else:
        cleaned["气味"] = []
    # 气味补充
    if "氣味補充" in entry and entry["氣味補充"]:
        cleaned["气味补充"] = [convert_t2s(item, cc) for item in entry["氣味補充"]]
    else:
        cleaned["气味补充"] = []
    # 附方：处理两种格式（dict 或 string）
    cleaned["附方"]  =[]
    if "附方" in entry and entry["附方"]:
        for fang in entry["附方"]:
            # 如果是字典结构
            if isinstance(fang,dict):
                cleaned["附方"].append({
                    "名称": convert_t2s(fang.get("名稱", ""), cc),
                    "方法": convert_t2s(fang.get("方法", ""), cc),
                })
            if isinstance(fang,str):
                cleaned["附方"].append({
                    "名称": "",
                    "方法": convert_t2s(fang, cc),
                })
    # 子类别
    cleaned["子类别"] = []
    if "類別" in entry and entry["類別"]:
        for sub in entry["類別"]:
            if isinstance(sub,dict):
                cleaned["子类别"].append(convert_t2s(sub.get("名字", ""), cc))
            elif isinstance(sub, str):
                cleaned["子类别"].append(convert_t2s(sub, cc))

    return cleaned

def main():
    print("=" * 50)
    print("数据清洗：加载 JSON → 繁转简 → 合并")
    print("=" * 50)
    #初始化繁转简体
    cc = OpenCC("t2s")
    #加载所有json文件
    all_herbs = load_all_json_files(RAW_JSON_DIR)
    print(f"共加载 {len(all_herbs)} 条药材记录")
    # 清洗
    #存储合格的药材列表
    cleaned_herbs = []
    #记录被过滤的药材条数
    skip_count = 0
    for entry in all_herbs:
        # 跳过空条目（没有名字的）
        name = entry.get("名字", "")
        if not name or name == "":
            skip_count += 1
            continue
        cleaned_herbs.append(clean_herb_entry(entry,cc))
    print(f"清洗完成：有效 {len(cleaned_herbs)} 条，跳过 {skip_count} 条")

    # 输出
    #创建输出文件夹 PROCESSED_DIR，存在则不创建
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    # 拼接输出文件完整路径：处理后目录下 cleaned_herbs.json。
    output_path = os.path.join(PROCESSED_DIR, "cleaned_herbs.json")
    #写入
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_herbs, f, ensure_ascii=False, indent=2)
    print(f"输出文件：{output_path}")

    # 打印前 3 条样本
    print("\n--- 前 3 条样本 ---")
    for h in cleaned_herbs[:3]:
        print(
            f"  {h['名字']} | {h['来源']['部']}部 | 别名 {len(h.get('別称', []))}个 | 附方 {len(h.get('附方', []))}个")

    print("\n清洗完成！")

if __name__ == "__main__":
    main()