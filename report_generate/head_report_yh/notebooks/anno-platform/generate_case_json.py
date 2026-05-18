import json
import os
import re
from typing import Any, Dict, List, Tuple


RECYCLE_FILE = "/yinghepool/mabingqi/med-swift/notebooks/data_filter/recycle_unlabeled_tiantan_test.jsonl"
TIANTAN_RAW = "/yinghepool/huangmengqian/code/daily/2025-11/1103/tiantan_brain.jsonl"
REPORT_RAW = "/yinghepool/huangmengqian/code/med-swift/med_projects/hmq_aisu_extract/scripts/1229_baichuan_runmore/inference/head-report-to-aisu-tiantan-11w/infer_results-best.jsonl"
OUT_FILE1_NAME = 'info.json'
OUT_FILE2_NAME = 'annotation-HeadReport2.0-TestDataset-tiantan162.json'

BASE_DIR = "/yinghepool/mm-data/anno-platform/datas/HeadReport2.0_CT_TestDataset_tiantan162_20260318"


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stream_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def parse_brain_report(brain_report: str) -> Tuple[str, str]:
    """从 brain_report 中分离 Findings 和 Impressions"""
    findings, conclusion = "", ""
    if not brain_report:
        return findings, conclusion
    findings_m = re.search(r"Findings[：:](.*?)(?:Impressions[：:]|$)", brain_report, re.DOTALL)
    impressions_m = re.search(r"Impressions[：:](.*?)$", brain_report, re.DOTALL)
    if findings_m:
        findings = findings_m.group(1).strip()
    if impressions_m:
        conclusion = impressions_m.group(1).strip()
    return findings, conclusion


def parse_pred_llm(pred_llm: Any) -> List[Dict[str, Any]]:
    """
    只从 REPORT_RAW 的 pred_llm 中读取结构化结果。
    pred_llm 应为:
      1. list
      2. JSON 字符串，且 loads 后为 list
    """
    if not pred_llm:
        return []

    if isinstance(pred_llm, list):
        return pred_llm

    if isinstance(pred_llm, str):
        try:
            parsed = json.loads(pred_llm)
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass

    return []


# ── 2. 加载 RECYCLE_FILE ──────────────────────────────────────────────────
print("Loading recycle file...")
recycle_data = load_jsonl(RECYCLE_FILE)
recycle_map = {item["study_instance_uid"]: item for item in recycle_data}
recycle_uids = set(recycle_map.keys())
print(f"  Recycle entries: {len(recycle_data)}")

# ── 3. 流式索引 TIANTAN_RAW（只保留 recycle 中的条目）────────────────────
print("Loading TIANTAN_RAW (streaming)...")
tiantan_map: Dict[str, dict] = {}
for item in stream_jsonl(TIANTAN_RAW):
    uid = item.get("study_instance_uid") or item.get("StudyInstanceUID", "")
    if uid in recycle_uids:
        tiantan_map[uid] = item
print(f"  Matched TIANTAN_RAW entries: {len(tiantan_map)}")

# ── 4. 流式索引 REPORT_RAW（key = (study_uid, series_uid)）──────────────
print("Loading REPORT_RAW (streaming)...")
report_map: Dict[str, Any] = {}
for item in stream_jsonl(REPORT_RAW):
    s_uid = item.get("study_instance_uid") or item.get("StudyInstanceUID", "")
    if s_uid:
        report_map[s_uid] = item.get("pred_llm", [])
print(f"  REPORT_RAW entries indexed: {len(report_map)}")

# ── 5. 逐条生成目录和文件 ─────────────────────────────────────────────────
os.makedirs(BASE_DIR, exist_ok=True)
missing_tiantan, missing_report = [], []

for recycle_item in recycle_data:
    study_uid = recycle_item["study_instance_uid"]
    brain_report = recycle_item.get("brain_report", "")

    # 5a. 获取 TIANTAN_RAW 的元数据
    tiantan_item = tiantan_map.get(study_uid)
    if tiantan_item is None:
        print(f"  WARNING: TIANTAN_RAW not found for study={study_uid}")
        missing_tiantan.append(study_uid)
        continue

    series_uid = (
        tiantan_item.get("series_instance_uid")
        or tiantan_item.get("SeriesInstanceUID", "")
    )
    path_image = recycle_item.get("series_zst_path", "")
    # spacing = tiantan_item.get("nii_spacing") or tiantan_item.get("spacing", [])
    size = tiantan_item.get("nii_size") or tiantan_item.get("size", [])

    # 5b. 创建目录
    case_dir = os.path.join(BASE_DIR, study_uid, series_uid)
    os.makedirs(case_dir, exist_ok=True)

    # 5c. 写 info.json
    info = {
        "study_instance_uid": study_uid,
        "series_instance_uid": series_uid,
        "spacing": [1.0, 1.0, 5.0],
        "size": size,
        "window_ww": 80,
        "window_wl": 40,
        "path_image": path_image,
    }
    with open(os.path.join(case_dir, OUT_FILE1_NAME), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    findings, conclusion = parse_brain_report(brain_report)

    # 5e. 获取 pred_llm items
    pred_llm_raw = report_map.get(study_uid)
    if pred_llm_raw is None:
        print(f"  WARNING: REPORT_RAW not found for study={study_uid}")
        missing_report.append(study_uid)
    pred_items = parse_pred_llm(pred_llm_raw)

    # 5f. 构建 instances
    instances = []
    for idx, pred_item in enumerate(pred_items):
        aiu_aisu_str = (pred_item.get("AIU_AISU") or "").strip()
        if not aiu_aisu_str:
            continue

        if "_" in aiu_aisu_str:
            aiu_val, aisu_val = aiu_aisu_str.split("_", 1)
            aiu_val = aiu_val.strip()
            aisu_val = aisu_val.strip()
        else:
            aiu_val = ""
            aisu_val = aiu_aisu_str

        instances.append({
            "id": f"inst_{idx + 1:03d}",
            "source": "gt",
            "aiu": aiu_val,
            "aisu": aisu_val,
            "anatomy": "",
            "importance": "",
            "tp_fp": None,
            "bbox": None,
            "points": [],
            "report_diagnosis": pred_item.get("disease", ""),
            "report_anatomy": pred_item.get("location", ""),
            "report_description": pred_item.get("description", ""),
            "note": "",
        })

    # 5g. 写 annotation json
    annotation = {
        "report_original": {
            "findings": findings,
            "conclusion": conclusion,
        },
        "report_modified":{
            "findings": "",
            "conclusion": "",
        },
        "global_tags": ["CT", "标准窗", "brain"],
        "instances": instances,
    }
    with open(os.path.join(case_dir, OUT_FILE2_NAME), "w", encoding="utf-8") as f:
        json.dump(annotation, f, ensure_ascii=False, indent=2)

print(f"\nDone! Total={len(recycle_data)}, "
      f"missing_tiantan={len(missing_tiantan)}, "
      f"missing_report={len(missing_report)}")