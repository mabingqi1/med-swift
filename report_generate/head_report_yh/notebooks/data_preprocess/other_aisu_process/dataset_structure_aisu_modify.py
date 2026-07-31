"""
1. 
将 JSONL 文件中 structure_aisu_v7 里 AIU_AISU 为 "未见异常" 的项
统一改为标准格式：
    {
        "AIU_AISU": "未见异常",
        "disease": "",
        "location": "颅脑",
        "description": <从 brain_report 提取的 Findings 文本>,
        "is_diagnosed": "true",
    }
原路覆盖写回同一文件。
"""
import json
import re

INPUT_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan-79k.jsonl"


def extract_findings_text(brain_report: str) -> str:
    """从 brain_report 中提取 Findings 段落。"""
    if not isinstance(brain_report, str):
        return ""
    if not brain_report.strip().startswith('Findings'):
        return brain_report.strip()
    match = re.search(
        r"Findings\s*:\s*(.*?)(?:\s*Impressions\s*:|$)",
        brain_report,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""
    findings = match.group(1).strip()
    return re.sub(r"\s+", "", findings)


def normalize_entry(entry: dict) -> dict:
    brain_report = entry['brain_report'] if 'brain_report' in entry else entry['wys']
    items = entry.get("structure_aisu_v7")
    if not isinstance(items, list):
        return entry

    new_items = []
    for item in items:
        if item.get("AIU_AISU", "").strip() == "未见异常":
            new_items.append({
                "AIU_AISU": "未见异常",
                "disease": "",
                "location": "颅脑",
                "description": extract_findings_text(brain_report),
                "is_diagnosed": "true",
            })
        else:
            new_items.append(item)

    entry["structure_aisu_v7"] = new_items
    return entry


def main():
    entries = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"共读取 {len(entries)} 条")

    modified = 0
    normalized = []
    for entry in entries:
        items = entry.get("structure_aisu_v7", [])
        before = [item for item in items if isinstance(items, list) and item.get("AIU_AISU", "").strip() == "未见异常"]
        new_entry = normalize_entry(entry)
        if before:
            modified += len(before)
        normalized.append(new_entry)

    with open(INPUT_PATH, "w", encoding="utf-8") as f:
        for entry in normalized:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"共修改 {modified} 个 '未见异常' 项，已覆盖写回: {INPUT_PATH}")


if __name__ == "__main__":
    main()
