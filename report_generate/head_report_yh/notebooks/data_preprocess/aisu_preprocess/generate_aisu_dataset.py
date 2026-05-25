"""
将 ch1_GOLD4.8k-AISUv3_label_v7.jsonl 中的 pred_llm 字段
转换为 structure_aisu_v7，并移除 pred_llm 后原路保存。

pred_llm 格式：
  "<think>\n\n</think>\n\n[{\"disease\": ..., \"AIU_AISU\": \"脑组织病变_脑梗死（>1.5cm）\", ...}]"
目标 structure_aisu_v7 item 格式：
    {"AIU_AISU": ..., "疾病": ..., "位置": ..., "描述": ...}

特殊处理：
    当 pred_llm 去掉 think 前缀后仅为 [] 时，生成一条 "未见异常" 记录，
    其中描述取 brain_report 的 Findings 段落。
    会移除所有 AIU_AISU 含 "无效" 的 dict；若移除后为空，也按 "未见异常" 处理。
"""
import json
import os
import re

FILE_PATH = '/yinghepool/luyan_mllm/aisu_extract/med-swift/med_projects/llm_brain_v3/inference/GOLD176k/infer_results-checkpoint-355.jsonl'
# OUTPUT_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B2-YiMai-437.jsonl"
OUTPUT_PATH = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan_YiMai-176k.jsonl"
THINK_PREFIX = "<think>\n\n</think>\n\n"


def extract_findings_text(brain_report: str) -> str:
    """从 brain_report 中提取 Findings 段落。"""
    if not isinstance(brain_report, str):
        return ""

    match = re.search(
        r"Findings\s*:\s*(.*?)(?:\s*Impressions\s*:|$)",
        brain_report,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ""

    findings = match.group(1).strip()
    return re.sub(r"\s+", "", findings)


def build_normal_structure(brain_report: str) -> list:
    return [{
        "AIU_AISU": "未见异常",
        "disease": "",
        "location": "",
        "description": extract_findings_text(brain_report),
        "is_diagnosed": ""
    }]


def pred_llm_to_structure(pred_llm: str, brain_report: str = "") -> list:
    """将 pred_llm 字符串解析并转为 structure_aisu_v7 列表。"""
    if not isinstance(pred_llm, str):
        return []
    text = pred_llm.replace(THINK_PREFIX, "").strip()
    if not text:
        return []

    if text == "[]":
        return build_normal_structure(brain_report)

    try:
        items = json.loads(text)
    except Exception:
        return []
    if not isinstance(items, list):
        return []
    
    # 移除所有 AIU_AISU 含 "无效" 的 dict
    items = [
        item for item in items
        if "无效" not in item.get("AIU_AISU", "").strip()
    ]
    if not items:
        return build_normal_structure(brain_report)
    
    result = []
    for item in items:
        diagnosed = item.get("is_diagnosed", "")
        if diagnosed == True or diagnosed == "是":
            is_diagnosed = "True"
        elif diagnosed == False or diagnosed == "否":
            is_diagnosed = "False"
        else: 
            is_diagnosed = ""
        
        result.append({
            "AIU_AISU": item.get("AIU_AISU", "").strip(),
            "disease": item.get("disease", "") if "disease" in item else item.get("疾病", ""),
            "location": item.get("location", "") if "location" in item else item.get("位置", ""),
            "description": item.get("description", "") if "description" in item else item.get("描述", ""),
            "is_diagnosed": is_diagnosed,
        })
    return result


def filter_existing_structure(items: list, brain_report: str) -> list:
    if not isinstance(items, list):
        return items
    filtered = [
        item for item in items
        if "无效" not in item.get("AIU_AISU", "").strip()
    ]
    if not filtered:
        return build_normal_structure(brain_report)
    return filtered


def normalize_entry(entry: dict) -> dict:
    pred_llm = entry.get("pred_llm")
    new_entry = {k: v for k, v in entry.items() if k != "pred_llm"}
    if pred_llm is not None:
        new_entry["structure_aisu_v7"] = pred_llm_to_structure(
            pred_llm,
            brain_report=entry.get("brain_report", ""),
        )
    elif "structure_aisu_v7" in new_entry:
        new_entry["structure_aisu_v7"] = filter_existing_structure(
            new_entry["structure_aisu_v7"],
            brain_report=entry.get("brain_report", ""),
        )
    return new_entry


def main():
    if not os.path.exists(FILE_PATH):
        print(f"错误: 找不到文件 {FILE_PATH}")
        return

    entries = []
    with open(FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))

    converted = sum(1 for e in entries if "pred_llm" in e)
    print(f"共读取 {len(entries)} 条，其中含 pred_llm 需转换: {converted} 条")

    normalized = [normalize_entry(e) for e in entries]

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for entry in normalized:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"转换完成，已保存到: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
