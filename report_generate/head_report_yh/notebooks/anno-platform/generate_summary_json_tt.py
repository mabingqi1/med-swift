import json

RECYCLE_FILE = "/yinghepool/mabingqi/med-swift/notebooks/data_filter/recycle_unlabeled_tiantan_test.jsonl"
TIANTAN_RAW = "/yinghepool/huangmengqian/code/daily/2025-11/1103/tiantan_brain.jsonl"
OUTPUT_FILE = "/yinghepool/mm-data/anno-platform/anno-list/HeadReport2.0_CT_TestDataset_tiantan162_20260318.json"


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


# 1. 从 recycle 文件中读取 study_instance_uid 列表（保持顺序）
recycle_data = load_jsonl(RECYCLE_FILE)
study_uids = [item["study_instance_uid"] for item in recycle_data]
print(f"Recycle file: {len(study_uids)} entries")

# 2. 从 tiantan_brain.jsonl 构建 study_uid -> series_uid 映射
print("Loading tiantan_brain.jsonl (may take a while)...")
study_to_series = {}
with open(TIANTAN_RAW, "r") as f:
    for line in f:
        if not line.strip():
            continue
        item = json.loads(line)
        sid = item.get("study_instance_uid") or item.get("StudyInstanceUID")
        ser = item.get("series_instance_uid") or item.get("SeriesInstanceUID")
        if sid and ser:
            study_to_series[sid] = ser

print(f"tiantan_brain.jsonl: {len(study_to_series)} entries indexed")

# 3. 生成输出列表
results = []
missing = []
for study_uid in study_uids:
    series_uid = study_to_series.get(study_uid)
    if series_uid is None:
        missing.append(study_uid)
        print(f"WARNING: series_uid not found for study_uid={study_uid}")
        continue
    results.append({
        "study_instance_uid": study_uid,
        "series_instance_uid": series_uid,
        "tags": ["CT", "Head"],
        "desc": "",
        "version_load": "HeadReport2.0-TestDataset-tiantan162",
        "version_save": "HeadReport2.0-TestDataset-tiantan162",
        "annotator": "default",
    })

print(f"Matched: {len(results)}, Missing: {len(missing)}")

# 4. 保存
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Saved {len(results)} entries to {OUTPUT_FILE}")