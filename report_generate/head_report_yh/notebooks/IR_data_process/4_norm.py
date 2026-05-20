import json
from pathlib import Path

input_jsons = [
    "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/IR_data_process/3_series_results_batch2_test.jsonl"
]
target_json = "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/IR_data_process/1_report2aisu_v1.3_test.jsonl"

OUT_DIR = Path("/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0")
out_merged = OUT_DIR / "ch2-GOLD5.3k-AISU-label_v7-val.jsonl"
out_no_zst = f"./{out_merged.stem}_no_zst.jsonl"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_aisu_items(items):
    """把不同来源的结构化标注统一成目标格式 structure_aisu_v7"""
    normalized = []
    for entry in items or []:
        aiu = entry.get("AIU", "")
        aisu = entry.get("AISU", "")
        diagnosed = entry.get("is_diagnosed")
        
        if diagnosed == "True" or diagnosed == "是":
            is_diagnosed = "True"
        elif diagnosed == "False" or diagnosed == "否":
            is_diagnosed = "False"
        else: 
            is_diagnosed = ""
        normalized.append({
            "AIU_AISU": f"{aiu}_{aisu}" if aiu or aisu else entry.get("AIU_AISU", ""),
            "disease": entry.get("disease", ""),
            "description": entry.get("description", ""),
            "location": entry.get("location", ""),
            "is_diagnosed": is_diagnosed,
        })
    return normalized


def build_brain_report(record):
    if record.get("brain_report"):
        return record["brain_report"]

    result = record.get("result") or {}
    wys = result.get("study_report_wys") or result.get("part_report_wys", "")
    wyg = result.get("study_report_wyg") or result.get("part_report_wyg", "")
    return f"Findings: {wys}\nImpression: {wyg}" if (wys or wyg) else ""


def pipeline_item_to_record(item):
    """将 pipeline 输出格式统一转为目标格式"""
    result = item.get("result") or {}
    return {
        "study_instance_uid": item.get("study_instance_uid", ""),
        "brain_report": build_brain_report(item),
        "structure_aisu_v7": normalize_aisu_items(result.get("structured_part_report")),
        "series_zst_path": result.get("path_zst") or result.get("series_zst_path", ""),
    }


def target_item_to_record(item):
    """将 target_json 中现有记录统一转为目标格式"""
    return {
        "study_instance_uid": item.get("study_instance_uid", ""),
        "brain_report": build_brain_report(item),
        "structure_aisu_v7": normalize_aisu_items(
            item.get("structure_aisu_v7") or item.get("structured_aisu")
        ),
        "series_zst_path": item.get("series_zst_path", ""),
    }


# Step 1: 读取 source，构建 zst 索引
source_records = []
for input_json in input_jsons:
    current_records = [pipeline_item_to_record(item) for item in read_jsonl(input_json)]
    source_records.extend(current_records)
    print(f"{input_json} 新增 {len(current_records)} 条，累计 {len(source_records)} 条")

seen = {}
for record in source_records:
    uid = record.get("study_instance_uid", "")
    if uid not in seen or (not seen[uid].get("series_zst_path") and record.get("series_zst_path")):
        seen[uid] = record
print(f"[dedup] 去重后共 {len(seen)} 条")

# Step 2: 读取 target_json，先转目标格式，再回填 zst
target_records = [target_item_to_record(item) for item in read_jsonl(target_json)]
print(f"{target_json} 共 {len(target_records)} 条")

matched = 0
for record in target_records:
    uid = record.get("study_instance_uid", "")
    if not record.get("series_zst_path") and uid in seen and seen[uid].get("series_zst_path"):
        record["series_zst_path"] = seen[uid]["series_zst_path"]
        matched += 1
print(f"[回填] 成功匹配并填入 series_zst_path: {matched} 条，未匹配: {len(target_records) - matched} 条")

# 写出
has_zst = [record for record in target_records if record.get("series_zst_path")]
no_zst = [record for record in target_records if not record.get("series_zst_path")]

with open(out_merged, "w", encoding="utf-8") as f:
    for record in has_zst:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

with open(out_no_zst, "w", encoding="utf-8") as f:
    for record in no_zst:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"[输出] {out_merged}: {len(has_zst)} 条")
print(f"[输出] {out_no_zst}: {len(no_zst)} 条")

