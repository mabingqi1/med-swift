"""
对比 structure_aisu_v7（label）与 structured_disease_AIU_AISU（pred）
计算 Precision / Recall / Micro-F1（多标签，按样本集合匹配）
"""
import re
import json
from collections import defaultdict
from typing import Set, List, Dict

JSONL_PATH = (
    "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh"
    "/notebooks/data_preprocess/aisu_preprocess/aisu_tmp_result.jsonl"
)


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def normalize(s: str) -> str:
    """去空白 + 去末尾 (非明确) 标记"""
    s = re.sub(r"\s+", "", str(s or "").strip())
    s = re.sub(r"\(非明确\)$", "", s)
    return s


def extract_labels(raw) -> Set[str]:
    """
    从 structure_aisu_v7 提取 AIU_AISU 集合。
    该字段可能是列表或 JSON 字符串，统一处理。
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return set()
    if not isinstance(raw, list):
        return set()
    result = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        val = normalize(item.get("AIU_AISU", ""))
        if val and not val.startswith("无效"):
            result.add(val)
    return result


def extract_preds(raw) -> Set[str]:
    """
    从 structured_disease_AIU_AISU 拼接 AIU_AISU 集合。
    该字段为列表，每项包含 AIU 和 AISU 键。
    """
    if not isinstance(raw, list):
        return set()
    result = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        aiu  = normalize(item.get("AIU",  ""))
        aisu = normalize(item.get("AISU", ""))
        if aiu and aisu and not aiu.startswith("无效"):
            result.add(f"{aiu}_{aisu}")
    return result


# ── 主逻辑 ────────────────────────────────────────────────────────────────────

all_labels: List[Set[str]] = []
all_preds:  List[Set[str]] = []

with open(JSONL_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        all_labels.append(extract_labels(record.get("structure_aisu_v7", [])))
        all_preds.append(extract_preds(record.get("structured_disease_AIU_AISU", [])))

# ── Micro P / R / F1（全局累计 TP/FP/FN）────────────────────────────────────

micro_tp = micro_fp = micro_fn = 0

cat_tp: Dict[str, int] = defaultdict(int)
cat_fp: Dict[str, int] = defaultdict(int)
cat_fn: Dict[str, int] = defaultdict(int)

for labels, preds in zip(all_labels, all_preds):
    tp_set = labels & preds
    fp_set = preds  - labels
    fn_set = labels - preds

    micro_tp += len(tp_set)
    micro_fp += len(fp_set)
    micro_fn += len(fn_set)

    for c in tp_set: cat_tp[c] += 1
    for c in fp_set: cat_fp[c] += 1
    for c in fn_set: cat_fn[c] += 1

micro_p  = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
micro_r  = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)
            if (micro_p + micro_r) > 0 else 0.0)

# ── Macro F1（label 侧类别的平均 F1）─────────────────────────────────────────

label_cats = set()
for labels in all_labels:
    label_cats.update(labels)

cat_details = []
for c in sorted(label_cats):
    tp = cat_tp[c]; fp = cat_fp[c]; fn = cat_fn[c]
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    cat_details.append((c, tp, fp, fn, p, r, f1))

macro_f1 = sum(x[-1] for x in cat_details) / len(cat_details) if cat_details else 0.0

# ── 输出 ──────────────────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"文件: {JSONL_PATH}")
print(f"{'='*60}")
print(f"  样本数      : {len(all_labels)}")
print(f"  类别数      : {len(label_cats)}")
print(f"  Micro TP    : {micro_tp}  FP: {micro_fp}  FN: {micro_fn}")
print(f"  Micro P     : {micro_p:.4f}")
print(f"  Micro R     : {micro_r:.4f}")
print(f"  Micro F1    : {micro_f1:.4f}")
print(f"  Macro F1    : {macro_f1:.4f}")
print(f"{'='*60}\n")

print(f"{'类别':<42} {'TP':>5} {'FP':>5} {'FN':>5} {'P':>7} {'R':>7} {'F1':>7}")
print("-" * 82)
for c, tp, fp, fn, p, r, f1 in sorted(cat_details, key=lambda x: -x[-1]):
    print(f"{c:<42} {tp:>5} {fp:>5} {fn:>5} {p:>7.4f} {r:>7.4f} {f1:>7.4f}")
