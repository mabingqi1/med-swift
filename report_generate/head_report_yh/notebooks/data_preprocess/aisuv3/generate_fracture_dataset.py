import json
import os

TARGET_AISU = {"骨骼病变软组织病变_颅骨骨折", "骨骼病变软组织病变_颅底骨折", "骨骼病变软组织病变_面颅骨骨折", 
               "骨骼病变软组织病变_骨肿瘤", "骨骼病变软组织病变_陈旧性骨折"}

SOURCE_FILES = [
    "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train.jsonl",
    "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD3k-AISUv3_label_v7-train.jsonl",
]

OUTPUT_FILE = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/Fracture-AISUv3_labelv7-train.jsonl"

EMPTY_AISU_ITEM = {
    "AIU_AISU": "未见异常",
    "疾病": "",
    "位置": "",
    "描述": "",
}

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


def filter_structure_aisu_v7(aisu_list: list) -> list:
    filtered = [
        item for item in aisu_list
        if item.get("AIU_AISU", "").strip() in TARGET_AISU
    ]
    return filtered if filtered else [EMPTY_AISU_ITEM.copy()]


total_written = 0

with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for src in SOURCE_FILES:
        count = 0
        with open(src, "r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                aisu_list = row.get("structure_aisu_v7", [])
                if any(item.get("AIU_AISU", "").strip() in TARGET_AISU for item in aisu_list):
                    row["structure_aisu_v7"] = filter_structure_aisu_v7(aisu_list)
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        print(f"{src}: 筛选出 {count} 条")
        total_written += count

print(f"共写入 {total_written} 条 -> {OUTPUT_FILE}")
