import json
from collections import defaultdict
from pathlib import Path
import random

# 手动指定需要定向选择的 AIU_AISU 标签。
TARGET_AISU_LABELS = [
    ""
    "脑组织病变_肿物",
    "脑室病变_蛛网膜下腔出血",
    "脑室病变_脑积水", 
    "鞍区病变_鞍区占位", 
    "脑组织病变_脑梗死（>1.5cm）", 

    "骨骼病变软组织病变_皮下软组织肿胀",
    # "脑组织病变_脑萎缩",
    "窦腔病变_鼻窦囊肿",
    "骨骼病变软组织病变_骨性突起",  
    "鞍区病变_空泡蝶鞍",
    "术后_鞍区术后"
]

def load_jsonl(file_path):
    """加载 JSONL 文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def count_aisu_labels(data):
    """统计每个 aisu 标签的总数"""
    label_counts = defaultdict(int)
    for item in data:
        struc_aisu = item.get("structure_aisu_v7", [])
        aisu_labels = [f"{aisu_dict.get('AIU_AISU')}" for aisu_dict in struc_aisu]
        for label in aisu_labels:
            label_counts[label] += 1
    return label_counts

def get_aisu_labels(item):
    """获取单条样本中的 AISU 标签列表"""
    struc_aisu = item.get("structure_aisu_v7", [])
    return [f"{aisu_dict.get('AIU_AISU')}" for aisu_dict in struc_aisu]

def count_target_labels(data, target_labels):
    """统计目标 AISU 标签在数据中的命中样本数"""
    target_label_set = set(target_labels)
    target_counts = defaultdict(int)
    for item in data:
        matched_labels = set(get_aisu_labels(item)) & target_label_set
        for label in matched_labels:
            target_counts[label] += 1
    return target_counts

def sample_data_by_target_labels(data, target_labels, max_samples=500):
    """
    按手动输入的 AISU 标签列表定向采样数据。
    只保留包含目标 AISU 标签的样本：
    - 如果某目标标签原始命中数小于 max_samples，则全部保留；
    - 如果某目标标签原始命中数大于等于 max_samples，则最多补到 max_samples。
    max_samples <= 0 时不限制每个目标标签数量。
    """
    if not target_labels:
        raise ValueError("TARGET_AISU_LABELS 为空，请先手动填写需要定向选择的 AISU 标签。")
    
    target_label_set = set(target_labels)
    target_counts = count_target_labels(data, target_labels)
    sampled_data = []
    sampled_ids = set()
    label_sampled_counts = defaultdict(int)
    
    for item in data:
        aisu_labels = get_aisu_labels(item)
        matched_labels = [label for label in aisu_labels if label in target_label_set]
        if not matched_labels:
            continue
        
        if max_samples <= 0:
            should_add = True
        else:
            should_add = False
            for label in matched_labels:
                original_count = target_counts[label]
                target_count = min(original_count, max_samples)
                if label_sampled_counts[label] < target_count:
                    should_add = True
                    break
        
        if should_add:
            item_key = id(item)
            if item_key in sampled_ids:
                continue
            sampled_ids.add(item_key)
            sampled_data.append(item)
            for label in matched_labels:
                label_sampled_counts[label] += 1
    
    return sampled_data, label_sampled_counts, target_counts

def save_jsonl(data, output_path):
    """保存为 JSONL 文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def main():
    input_file = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan-79k.jsonl'
    output_file = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt79k-AISU_labelv7-train-q2_aisu_2000.jsonl'
    
    # 定义阴性样本与采样后阳性样本的比例 (例如 0.5 表示 2阳:1阴)
    NEGATIVE_RATIO = 0.0
    MAX_SAMPLES_PER_CLASS = 2000 

    print("加载数据...")
    data = load_jsonl(input_file)
    print(f"原始总样本数: {len(data)}")
    
    # 1. 分离阳性与阴性数据
    pos_data = []
    neg_data = []
    
    for item in data:
        struc_aisu = item.get('structure_aisu_v7')
        if struc_aisu and struc_aisu[0].get("AIU_AISU") == "未见异常":
            neg_data.append(item)
        else:
            pos_data.append(item)
                
            
    print(f"阳性原始样本数: {len(pos_data)}")
    print(f"阴性原始样本数: {len(neg_data)}")

    print("\n统计阳性标签频率...")
    label_counts = count_aisu_labels(pos_data) # 只统计阳性数据的标签
    print(f"标签种类数: {len(label_counts)}")
    
    print("\n手动指定的目标 AISU 标签:")
    for label in TARGET_AISU_LABELS:
        print(f"  {label}: 原始命中 {label_counts.get(label, 0)}")
    
    print("\n开始按目标 AISU 标签对阳性数据进行定向采样...")
    sampled_pos_data, label_sampled_counts, target_counts = sample_data_by_target_labels(
        pos_data,
        TARGET_AISU_LABELS,
        max_samples=MAX_SAMPLES_PER_CLASS,
    )
    print(f"阳性数据采样后数量: {len(sampled_pos_data)}")
    
    print("\n目标 AISU 标签采样统计:")
    for label in TARGET_AISU_LABELS:
        print(f"  {label}: {label_sampled_counts.get(label, 0)} / {target_counts.get(label, 0)}")
    
    # 2. 对阴性数据进行配比采样
    target_neg_count = int(len(sampled_pos_data) * NEGATIVE_RATIO)
    print(f"\n开始采样阴性数据 (比例 {NEGATIVE_RATIO}, 目标数量: {target_neg_count})...")
    
    # 如果阴性数据原本就少于目标，则全部取用；否则随机抽取
    if len(neg_data) <= target_neg_count:
        sampled_neg_data = neg_data
        print(f"警告: 原始阴性数据不足 (仅 {len(neg_data)}), 全部保留。")
    else:
        # 为了随机性，先shuffle一下（如果数据未shuffle过）
        random.shuffle(neg_data)
        sampled_neg_data = neg_data[:target_neg_count]
    
    print(f"阴性数据最终数量: {len(sampled_neg_data)}")

    # 3. 合并并最终打乱
    final_data = sampled_pos_data + sampled_neg_data
    random.shuffle(final_data)
    
    print(f"\n最终数据集总数: {len(final_data)} (阳性: {len(sampled_pos_data)} + 阴性: {len(sampled_neg_data)})")
    
    print(f"\n保存采样数据到: {output_file}")
    save_jsonl(final_data, output_file)
    print("完成!")

if __name__ == '__main__':
    main()
