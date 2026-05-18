"""
从 JSONL 文件中按 AISU 标签提取验证集。

策略（查缺补漏）：
1. 统计每个 AISU 的总条目数，按数量倒序决定处理顺序。
2. 从数量最多的 AISU 开始，逐一遍历数据集，
   在提取下一个 AISU 前，先计算已选条目中该 AISU 已有多少，
   再从剩余条目中补足到 min(总数, 50) 为止。
3. 每次补充均从尚未被选入结果集的条目中选取（充分利用多标签）。
"""
import json
import os
from collections import Counter, defaultdict

INPUT_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD4.8k-AISUv3_label_v7.jsonl"
OUTPUT_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD1.8k-AISUv3_label_v7-val.jsonl"
REMAIN_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD3k-AISUv3_label_v7-train.jsonl"

NEG_FLAG = "未见异常"
TARGET_PER_AISU = 50


def get_aisu_list(entry: dict) -> list[str]:
    """提取一条记录中所有非阴性的 AISU 标签。"""
    items = entry.get("structure_aisu_v7")
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except Exception:
            items = []
    result = []
    for item in items:
        aisu = (item.get("AIU_AISU") or "").strip()
        if aisu and aisu != NEG_FLAG:
            result.append(aisu)
    return result


def main():
    if not os.path.exists(INPUT_PATH):
        print(f"错误: 找不到文件 {INPUT_PATH}")
        return

    # ── 第一遍：读取所有条目，统计每个 AISU 总量 ──────────────────────────
    all_entries = []
    aisu_total = Counter()          # AISU -> 该标签在全集中出现的条目数
    entry_aisu_map: list[list[str]] = []   # 与 all_entries 对应

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            labels = get_aisu_list(entry)
            all_entries.append(entry)
            entry_aisu_map.append(labels)
            for lbl in set(labels):   # 每条只计一次
                aisu_total[lbl] += 1

    total_entries = len(all_entries)
    print(f"共读取 {total_entries} 条数据，发现 {len(aisu_total)} 个 AISU 标签")

    # ── 按总量倒序确定处理顺序 ────────────────────────────────────────────
    sorted_aisus = [aisu for aisu, _ in aisu_total.most_common()]

    # ── 第二遍：查缺补漏式提取 ───────────────────────────────────────────
    selected_idx: set[int] = set()          # 已选条目的下标
    aisu_selected_count = Counter()          # 当前已选条目中各 AISU 的数量

    # 为加速查找：aisu -> 含该标签的条目下标列表
    aisu_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, labels in enumerate(entry_aisu_map):
        for lbl in set(labels):
            aisu_to_indices[lbl].append(idx)

    for aisu in sorted_aisus:
        total_avail = aisu_total[aisu]
        target = min(total_avail, TARGET_PER_AISU)
        already = aisu_selected_count[aisu]
        need = target - already
        if need <= 0:
            continue

        # 从含该 AISU 的条目中，优先选尚未入选的
        candidates = [i for i in aisu_to_indices[aisu] if i not in selected_idx]
        chosen = candidates[:need]

        for idx in chosen:
            selected_idx.add(idx)
            # 同时更新该条目所有 AISU 的计数
            for lbl in set(entry_aisu_map[idx]):
                aisu_selected_count[lbl] += 1

    # ── 写出结果 ──────────────────────────────────────────────────────────
    selected_entries = [all_entries[i] for i in sorted(selected_idx)]
    remaining_entries = [all_entries[i] for i in range(total_entries) if i not in selected_idx]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for entry in selected_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    with open(REMAIN_PATH, "w", encoding="utf-8") as f:
        for entry in remaining_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n已选条目数: {len(selected_entries)}")
    print(f"结果写入: {OUTPUT_PATH}")
    print(f"剩余条目数: {len(remaining_entries)}")
    print(f"剩余写入: {REMAIN_PATH}")

    # ── 验证：各 AISU 实际提取数量 ───────────────────────────────────────
    print(f"\n{'AISU 标签':<35} | {'全集总数':<8} | {'已提取':<8} | {'目标':<6}")
    print("-" * 65)
    for aisu, total in aisu_total.most_common():
        target = min(total, TARGET_PER_AISU)
        got = aisu_selected_count[aisu]
        flag = " !" if got < target else ""
        print(f"{aisu:<35} | {total:<8} | {got:<8} | {target:<6}{flag}")


if __name__ == "__main__":
    main()
