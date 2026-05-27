import json
from collections import defaultdict
from pathlib import Path
import random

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

def get_min_frequency_label(aisu_labels, label_counts):
    """获取样本中频率最低的标签及其频率"""
    if not aisu_labels:
        return None, float('inf')
    
    min_label = None
    min_count = float('inf')
    for label in aisu_labels:
        if label_counts[label] < min_count:
            min_count = label_counts[label]
            min_label = label
    return min_label, min_count

def sample_data(data, label_counts, max_samples=1000):
    """
    按照最少标签优先的策略采样数据
    优先保证低于1000例的标签全部提取，高于1000例的标签至少取1000例（可以超过）
    """
    # 为每个样本计算其最低频率标签
    samples_with_priority = []
    for item in data:
        struc_aisu = item.get("structure_aisu_v7", [])
        aisu_labels = [f"{aisu_dict.get('AIU_AISU')}" for aisu_dict in struc_aisu]
        min_label, min_count = get_min_frequency_label(aisu_labels, label_counts)
        samples_with_priority.append((min_count, item, aisu_labels))
    
    # 按照最低频率排序（从低到高）
    samples_with_priority.sort(key=lambda x: x[0])
    
    # 开始采样
    sampled_data = []
    label_sampled_counts = defaultdict(int)
    
    for min_count, item, aisu_labels in samples_with_priority:
        # 检查是否有任何小于1000例的标签还未达到其原始数量
        has_small_label_need_more = False
        for label in aisu_labels:
            original_count = label_counts[label]
            if original_count < max_samples:
                # 对于小于1000例的标签，必须全部提取
                if label_sampled_counts[label] < original_count:
                    has_small_label_need_more = True
                    break
        
        # 如果有小于1000例的标签还需要样本，直接添加
        if has_small_label_need_more:
            sampled_data.append(item)
            for label in aisu_labels:
                label_sampled_counts[label] += 1
        else:
            # 所有标签都是大于等于1000例的，检查是否所有标签都至少有1000例
            can_add = True
            for label in aisu_labels:
                if label_sampled_counts[label] >= max_samples:
                    can_add = False
                    break
            
            if can_add:
                sampled_data.append(item)
                for label in aisu_labels:
                    label_sampled_counts[label] += 1
    
    return sampled_data, label_sampled_counts

def save_jsonl(data, output_path):
    """保存为 JSONL 文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def main():
    input_file = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train.jsonl'
    output_file = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train-sample1k_pos.jsonl'
    
    # 定义阴性样本与采样后阳性样本的比例 (例如 0.5 表示 2阳:1阴)
    NEGATIVE_RATIO = 0.0
    MAX_SAMPLES_PER_CLASS = 1000 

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
    
    # ...existing code...
    # (打印排序逻辑可以保留，但只针对 label_counts)
    
    print("\n开始对阳性数据进行采样...")
    # 只对阳性数据应用长尾采样策略
    sampled_pos_data, label_sampled_counts = sample_data(pos_data, label_counts, max_samples=MAX_SAMPLES_PER_CLASS)
    print(f"阳性数据采样后数量: {len(sampled_pos_data)}")
    
    # ...existing code...
    # (打印各标签采样统计逻辑保留)
    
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
