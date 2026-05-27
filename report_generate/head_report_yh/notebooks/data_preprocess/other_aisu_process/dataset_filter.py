



import json
import re

FILE_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/tt_ym8k-AISUv3_labelv4.3-test.jsonl"
FILTER_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/tt_ym7.3k-AISUv3_labelv4.3-FilterContrastAndCTA-test.jsonl"

# 匹配日期格式：XXXX-X-XX / XXXX.XX.XX / XXXX年X月X日
DATE_PATTERN = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{4}\.\d{1,2}\.\d{1,2}"
    r"|\d{4}年\d{1,2}月\d{1,2}日"
)

def should_filter(record: dict) -> bool:
    report = record.get("brain_report", "")
    if DATE_PATTERN.search(report):
        return True
    if "前片" in report or "原片" in report:
        return True
    if "头颅CTA" in report or "颅脑CTA" in report:
        return True
    return False

total = 0
kept = 0
filtered = 0

with open(FILE_PATH, "r", encoding="utf-8") as fin, \
     open(FILTER_PATH, "w", encoding="utf-8") as fout:
    for line in fin:
        line = line.strip()
        if not line:
            continue
        total += 1
        record = json.loads(line)
        if should_filter(record):
            filtered += 1
        else:
            fout.write(line + "\n")
            kept += 1

print(f"总计: {total}  保留: {kept}  过滤: {filtered}")
