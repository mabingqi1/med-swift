''' 
训练数据分布统计
'''
import json
from collections import Counter
import os

FILE_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt79k-AISU_labelv7-train-sample500_pos.jsonl"
aisu_txt = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v7.txt"
# aisu_txt = ["骨骼病变软组织病变_颅骨骨折", "骨骼病变软组织病变_颅底骨折", "骨骼病变软组织病变_面颅骨骨折", "骨骼病变软组织病变_骨肿瘤", "骨骼病变软组织病变_陈旧性骨折"]

NEG_KEY = "[阴性/无异常]"
NEG_FLAG = "未见异常"

def extract_json_list(text):
    if text is None:
        return []
    if isinstance(text, list):
        return text
    if not isinstance(text, str):
        return []

    text = text.strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []

def load_aisu_labels(txt_path):
    """读取 aisu_txt 中定义的所有完整标签"""
    if isinstance(txt_path, list):
        return set(txt_path)
    elif not os.path.exists(txt_path):
        print(f"警告: 找不到标签文件 {txt_path}")
        return set()
    else:
        with open(txt_path, 'r', encoding='utf-8') as f:
            return {line.strip() for line in f if line.strip()}


def analyze_disease_distribution_aisu(file_path, aisu_label_path=None):
    disease_counts = Counter()
    total_lines = 0
    total_disease_instances = 0

    if not os.path.exists(file_path):
        print(f"错误: 找不到文件 {file_path}")
        return

    print(f"正在读取文件: {file_path} ...")

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            total_lines += 1
            data = json.loads(line)
            pred_llm = data.get("structure_aisu_v7")
            # pred_llm = data.get('structured_aisu')
            if isinstance(pred_llm, str):
                struct_items = pred_llm.replace("<think>\n\n</think>\n\n", "")
                struct_items = extract_json_list(struct_items)
            else:   
                struct_items = pred_llm
            

            # 过滤阳性：aisu 非空且不等于 "未见异常"
            positive_items = []
            for item in struct_items:
                # aisu = item['AISU'] if 'AISU' in item else item.get('aisu', '')
                aisu = item.get('AIU_AISU')
                if aisu and aisu != NEG_FLAG:
                    positive_items.append(item)

            # 阴性：列表为空或仅包含 "未见异常"
            if not positive_items:
                disease_counts[NEG_KEY] += 1
                continue

            # 阳性：统计完整 AIU_AISU key
            for item in positive_items:
                # aisu = item['AISU'] if 'AISU' in item else item.get('aisu', '')
                # aiu  = item.get('AIU', '') or item.get('aiu', '')
                # disease_name = f"{aiu}_{aisu}" if aiu else aisu
                disease_name = item.get('AIU_AISU')
                disease_counts[disease_name] += 1
                total_disease_instances += 1

            # except json.JSONDecodeError:
            #     print(f"警告: 第 {total_lines} 行 JSON 解析失败，已跳过。")
            # except Exception as e:
            #     print(f"警告: 第 {total_lines} 行处理出错: {e}")

    print("\n" + "="*50)
    print(f"统计完成！共处理 {total_lines} 条数据")
    print("="*50)

    # 合并 aisu_txt 定义的标签（未出现的计数为 0）
    defined_labels = set()
    if aisu_label_path:
        defined_labels = load_aisu_labels(aisu_label_path)
        for label in defined_labels:
            if label not in disease_counts:
                disease_counts[label] = 0

    # 主表只显示在 aisu_txt 中定义的标签（以及阴性）
    sorted_stats = sorted(
        [(name, cnt) for name, cnt in disease_counts.items()
         if name == NEG_KEY or not defined_labels or name in defined_labels],
        key=lambda x: x[1], reverse=True
    )

    print(f"{'疾病名称':<30} | {'数量':<10} | {'占比':<10}")
    print("-" * 56)
    for name, count in sorted_stats:
        percentage = (count / total_lines) * 100 if total_lines else 0
        print(f"{name:<30} | {count:<10} | {percentage:.2f}%")

    print("-" * 56)
    print(f"总样本数 (Videos): {total_lines}")
    print(f"检出疾病标签总数 (Label Instances): {total_disease_instances}")
    print(f"阴性样本数: {disease_counts[NEG_KEY]}")

    # 输出在数据中出现但不在 aisu_txt 中定义的 AISU 名称
    if defined_labels:
        defined_labels = load_aisu_labels(aisu_label_path)
        unknown = sorted(
            [(name, cnt) for name, cnt in disease_counts.items()
             if name != NEG_KEY and cnt > 0 and name not in defined_labels],
            key=lambda x: x[1], reverse=True
        )
        if unknown:
            print()
            print("="*50)
            print(f"数据中出现但不在标签文件中定义的 AISU（共 {len(unknown)} 个）:")
            print("="*50)
            print(f"{'AISU 名称':<30} | {'数量':<10}")
            print("-" * 44)
            for name, cnt in unknown:
                print(f"{name:<30} | {cnt:<10}")
        else:
            print("\n所有数据中的 AISU 均在标签文件中定义。")

if __name__ == "__main__":
    analyze_disease_distribution_aisu(FILE_PATH, aisu_label_path=aisu_txt)