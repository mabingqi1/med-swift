import json
from pathlib import Path

import pandas as pd


EXCEL_PATH = Path(
    "/yinghepool/mabingqi/med-projects/report_generate/head_report_yh/notebooks/CT颅脑产品测试集（天坛）.xlsx"
)
JSONL_PATH = Path(
    "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldTianTan-710-new_thick.jsonl"
)
OUTPUT_PATH = JSONL_PATH.with_name(
    "TEST-AISU-label_v7-GoldTianTan-710-new_thick-annotated.jsonl"
)


def clean_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def diagnosed_value(value: object) -> str:
    text = clean_cell(value).lower()
    return "True" if text in {"y", "yes", "true", "1", "是"} else "False"


def load_excel_annotations() -> dict[str, dict]:
    df = pd.read_excel(EXCEL_PATH, engine="xlrd", dtype=str)
    required_cols = {
        "studyInstanceUid",
        "标注报告描述",
        "标注报告诊断",
        "同义词",
        "部位",
        "描述",
        "AIU_AISU",
        "是否明确诊断",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Excel missing columns: {sorted(missing)}")

    annotations: dict[str, dict] = {}
    for uid, group in df.groupby("studyInstanceUid", sort=False):
        uid = clean_cell(uid)
        if not uid:
            continue

        first = group.iloc[0]
        findings = clean_cell(first["标注报告描述"])
        impressions = clean_cell(first["标注报告诊断"])
        structure = []
        for _, row in group.iterrows():
            aiu_aisu = clean_cell(row["AIU_AISU"])
            if not aiu_aisu:
                continue
            structure.append(
                {
                    "AIU_AISU": aiu_aisu,
                    "disease": clean_cell(row["同义词"]),
                    "location": clean_cell(row["部位"]),
                    "description": clean_cell(row["描述"]),
                    "is_diagnosed": diagnosed_value(row["是否明确诊断"]),
                }
            )

        annotations[uid] = {
            "brain_report": f"Findings:{findings}\nImpressions:{impressions}",
            "structure_aisu_v7": structure,
        }
    return annotations


def main() -> None:
    annotations = load_excel_annotations()
    total = 0
    matched = 0
    unmatched_jsonl_uids = []

    with JSONL_PATH.open("r", encoding="utf-8") as fin, OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            total += 1
            obj = json.loads(line)
            uid = clean_cell(obj.get("study_instance_uid") or obj.get("studyInstanceUid"))
            annotation = annotations.get(uid)
            if annotation is None:
                unmatched_jsonl_uids.append(uid)
            else:
                matched += 1
                obj["brain_report"] = annotation["brain_report"]
                obj["structure_aisu_v7"] = annotation["structure_aisu_v7"]
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    unused_excel_uids = sorted(set(annotations) - set(load_jsonl_uids(JSONL_PATH)))
    print(f"Excel UID count: {len(annotations)}")
    print(f"JSONL rows: {total}")
    print(f"Matched rows: {matched}")
    print(f"Unmatched JSONL rows: {len(unmatched_jsonl_uids)}")
    print(f"Unused Excel UIDs: {len(unused_excel_uids)}")
    print(f"Output: {OUTPUT_PATH}")
    if unmatched_jsonl_uids:
        print("First unmatched JSONL UIDs:")
        for uid in unmatched_jsonl_uids[:10]:
            print(uid)
    if unused_excel_uids:
        print("First unused Excel UIDs:")
        for uid in unused_excel_uids[:10]:
            print(uid)


def load_jsonl_uids(path: Path) -> list[str]:
    uids = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            obj = json.loads(line)
            uids.append(clean_cell(obj.get("study_instance_uid") or obj.get("studyInstanceUid")))
    return uids


if __name__ == "__main__":
    main()
