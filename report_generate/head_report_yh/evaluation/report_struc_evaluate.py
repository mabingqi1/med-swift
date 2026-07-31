"""
评测 structure_aisu_v7.AIU_AISU (label) vs structured_disease_AIU_AISU.AIU_AISU (pred)
计算 multi-label per-study 的 micro / macro F1
"""
import re
import json
import argparse
from collections import defaultdict
from typing import List, Set, Dict, Tuple


def normalize(s: str) -> str:
    """去除空白和末尾的 (非明确) 标记，统一格式"""
    s = re.sub(r"\s+", "", str(s or "").strip())
    s = re.sub(r"\(非明确\)$", "", s)
    return s


def extract_labels(structure_list: list) -> Set[str]:
    """从 structure_aisu_v7 提取 AIU_AISU 集合"""
    result = set()
    if not isinstance(structure_list, list):
        return result
    for item in structure_list:
        if not isinstance(item, dict):
            continue
        aiu_aisu = normalize(item.get("AIU_AISU", ""))
        if aiu_aisu and "无效" not in aiu_aisu:
            result.add(aiu_aisu)
    return result


def extract_preds(structured_list: list) -> Set[str]:
    """从 structured_disease_AIU_AISU 拼接 AIU_AISU 集合"""
    result = set()
    if not isinstance(structured_list, list):
        return result
    for item in structured_list:
        if not isinstance(item, dict):
            continue
        aiu = normalize(item.get("AIU", ""))
        aisu = normalize(item.get("AISU", ""))
        if aiu and aisu and "无效" not in aiu:
            result.add(f"{aiu}_{aisu}")
    return result


def compute_f1(
    all_labels: List[Set[str]],
    all_preds: List[Set[str]],
) -> Dict[str, float]:
    """
    计算 micro F1 和 macro F1。

    每条样本视为多标签分类，集合交集为 TP。
    micro:  全局累计 TP/FP/FN 后计算
    macro:  先按类别计算 F1，再取算术平均
    """
    assert len(all_labels) == len(all_preds)

    # micro 累计
    micro_tp = micro_fp = micro_fn = 0

    # macro: 按类别累计
    cat_tp: Dict[str, int] = defaultdict(int)
    cat_fp: Dict[str, int] = defaultdict(int)
    cat_fn: Dict[str, int] = defaultdict(int)
    all_cats: Set[str] = set()

    for labels, preds in zip(all_labels, all_preds):
        all_cats.update(labels)
        all_cats.update(preds)

        tp_set = labels & preds
        fp_set = preds - labels
        fn_set = labels - preds

        micro_tp += len(tp_set)
        micro_fp += len(fp_set)
        micro_fn += len(fn_set)

        for c in tp_set:
            cat_tp[c] += 1
        for c in fp_set:
            cat_fp[c] += 1
        for c in fn_set:
            cat_fn[c] += 1

    # micro F1
    micro_prec = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
    micro_rec  = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
    micro_f1   = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)
                  if (micro_prec + micro_rec) > 0 else 0.0)

    # macro F1（只统计 label 侧出现过的类别，以避免纯 FP 类别拉低）
    label_cats = set()
    for labels in all_labels:
        label_cats.update(labels)

    cat_f1s = []
    for c in sorted(label_cats):
        tp = cat_tp[c]
        fp = cat_fp[c]
        fn = cat_fn[c]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        cat_f1s.append((c, tp, fp, fn, prec, rec, f1))

    macro_f1 = sum(x[-1] for x in cat_f1s) / len(cat_f1s) if cat_f1s else 0.0

    return {
        "micro_precision": micro_prec,
        "micro_recall":    micro_rec,
        "micro_f1":        micro_f1,
        "macro_f1":        macro_f1,
        "n_samples":       len(all_labels),
        "n_categories":    len(label_cats),
        "cat_details":     cat_f1s,
    }


def iter_records(jsonl_path: str):
    """支持每条记录跨多行的 JSON 文件（以及标准 JSONL 格式）"""
    decoder = json.JSONDecoder()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        content = f.read()
    pos = 0
    n = len(content)
    while pos < n:
        # 跳过空白
        while pos < n and content[pos] in " \t\n\r":
            pos += 1
        if pos >= n:
            break
        try:
            obj, end = decoder.raw_decode(content, pos)
            yield obj
            pos = end
        except json.JSONDecodeError:
            # 跳到下一行继续
            nl = content.find("\n", pos)
            if nl == -1:
                break
            pos = nl + 1


def evaluate_file(jsonl_path: str, verbose: bool = False) -> None:
    all_labels: List[Set[str]] = []
    all_preds:  List[Set[str]] = []

    for record in iter_records(jsonl_path):
        labels = extract_labels(record.get("structure_aisu_v7", []))
        preds  = extract_preds(record.get("structured_disease_AIU_AISU", []))
        all_labels.append(labels)
        all_preds.append(preds)

    if not all_labels:
        print("未读取到任何有效样本")
        return

    result = compute_f1(all_labels, all_preds)

    print(f"\n{'='*60}")
    print(f"评测文件: {jsonl_path}")
    print(f"{'='*60}")
    print(f"  样本数     : {result['n_samples']}")
    print(f"  类别数     : {result['n_categories']}")
    print(f"  Micro P    : {result['micro_precision']:.4f}")
    print(f"  Micro R    : {result['micro_recall']:.4f}")
    print(f"  Micro F1   : {result['micro_f1']:.4f}")
    print(f"  Macro F1   : {result['macro_f1']:.4f}")
    print(f"{'='*60}\n")

    if verbose:
        print(f"{'类别':<40} {'TP':>5} {'FP':>5} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7}")
        print("-" * 80)
        for c, tp, fp, fn, p, r, f1 in sorted(result["cat_details"], key=lambda x: -x[-1]):
            print(f"{c:<40} {tp:>5} {fp:>5} {fn:>5} {p:>7.4f} {r:>7.4f} {f1:>7.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评测 structure_aisu_v7 vs structured_disease_AIU_AISU")
    parser.add_argument("jsonl", nargs="?",
                        default="/yinghepool/mabingqi/med-projects/report_generate/head_report_yh"
                                "/notebooks/data_preprocess/aisu_preprocess/aisu_tmp_result_tt.jsonl",
                        help="待评测的 JSONL 文件路径")
    parser.add_argument("--verbose", "-v", action="store_true", help="输出各类别详细 F1")
    args = parser.parse_args()

    evaluate_file(args.jsonl, verbose=args.verbose)
