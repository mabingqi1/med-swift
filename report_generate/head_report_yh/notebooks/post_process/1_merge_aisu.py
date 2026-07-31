import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


INPUT_PATH = Path("/yinghepool/mabingqi/med-projects/exps/v1.1/HeadReportAISU_CPT-tt20w_SFT-29k/v1/output/inference/HeadReport-TEST-AISU-label_v7-GoldTianTan-710-v2/infer_results-checkpoint-600.jsonl")
OUTPUT_PATH = Path(f"{INPUT_PATH.parent}/{INPUT_PATH.stem}_1-merge_aisu_tmp{INPUT_PATH.suffix}")

STRUCTURE_FIELD = "structure_aisu_v7"
PRED_FIELD = "pred_llm"

REPLACE_AIU_AISU = {
    "窦腔病变_鼻窦黏膜增厚": "窦腔病变_鼻窦炎",
}
DROP_AIU_AISU = {
    "脑血管病变_血栓形成",
    "脑血管病变_血管畸形/变异",
    "脑血管病变_海绵状血管瘤",
    "鼻腔病变_鼻中隔偏曲",
    "鼻腔病变_鼻甲肥大",
    "其它病变_腺样体肥大"
}
# PARTIAL_DROP_AIU_AISU = {
#     "鼻腔病变_鼻中隔偏曲",
#     "鼻腔病变_鼻甲肥大",
#     "其它病变_腺样体肥大"
# }

def apply_aisu_rules(items: Any) -> Tuple[Any, int, int]:
    if not isinstance(items, list):
        return items, 0, 0

    normalized: List[Dict[str, Any]] = []
    replaced = 0
    dropped = 0

    for item in items:
        if not isinstance(item, dict):
            normalized.append(item)
            continue

        aiu_aisu = str(item.get("AIU_AISU", "")).strip()
        if aiu_aisu in DROP_AIU_AISU:
            dropped += 1
            continue
        
        # if aiu_aisu in PARTIAL_DROP_AIU_AISU:
        #     import random
        #     if random.random() < 1.0:
        #         dropped += 1
        #         continue
        
        if aiu_aisu in REPLACE_AIU_AISU:
            item = dict(item)
            item["AIU_AISU"] = REPLACE_AIU_AISU[aiu_aisu]
            replaced += 1

        normalized.append(item)

    return normalized, replaced, dropped


def parse_pred_llm(text: Any) -> Optional[List[Dict[str, Any]]]:
    if not isinstance(text, str):
        return None

    text = text.replace("\r", "").strip()
    if not text:
        return []

    parsed = try_parse_one(text)
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]

    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if len(parts) > 1:
        items: List[Dict[str, Any]] = []
        for part in parts:
            parsed = try_parse_one(part)
            if isinstance(parsed, dict):
                items.append(parsed)
            elif isinstance(parsed, list):
                items.extend(item for item in parsed if isinstance(item, dict))
        if items:
            return items

    items = []
    for block in iter_brace_blocks(text):
        parsed = try_parse_one(block)
        if isinstance(parsed, dict):
            items.append(parsed)
    return items if items else None


def try_parse_one(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    try:
        return json.loads(text)
    except Exception:
        return None


def iter_brace_blocks(text: str):
    start = None
    depth = 0
    in_string = False
    quote = ""
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                in_string = False
            continue

        if ch in ("'", '"'):
            in_string = True
            quote = ch
            continue

        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    yield text[start:idx + 1]
                    start = None


def format_pred_llm(items: List[Dict[str, Any]]) -> str:
    return "\n\n".join(str(item) for item in items)


def process_entry(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    stats = {
        "structure_replaced": 0,
        "structure_dropped": 0,
        "pred_replaced": 0,
        "pred_dropped": 0,
        "pred_parse_failed": 0,
    }

    entry[STRUCTURE_FIELD], replaced, dropped = apply_aisu_rules(entry.get(STRUCTURE_FIELD))
    stats["structure_replaced"] += replaced
    stats["structure_dropped"] += dropped

    if PRED_FIELD in entry:
        pred_items = parse_pred_llm(entry.get(PRED_FIELD))
        if pred_items is None:
            stats["pred_parse_failed"] += 1
        else:
            pred_items, replaced, dropped = apply_aisu_rules(pred_items)
            entry[PRED_FIELD] = format_pred_llm(pred_items)
            stats["pred_replaced"] += replaced
            stats["pred_dropped"] += dropped

    return entry, stats


def main() -> None:
    total = 0
    stats = {
        "structure_replaced": 0,
        "structure_dropped": 0,
        "pred_replaced": 0,
        "pred_dropped": 0,
        "pred_parse_failed": 0,
    }

    with INPUT_PATH.open("r", encoding="utf-8") as fin, OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue

            entry = json.loads(line)
            entry, entry_stats = process_entry(entry)
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

            total += 1
            for key, value in entry_stats.items():
                stats[key] += value

    print(f"读取 {total} 条")
    print(f"{STRUCTURE_FIELD} 替换 {stats['structure_replaced']} 项，删除 {stats['structure_dropped']} 项")
    print(f"{PRED_FIELD} 替换 {stats['pred_replaced']} 项，删除 {stats['pred_dropped']} 项")
    print(f"{PRED_FIELD} 解析失败 {stats['pred_parse_failed']} 条")
    print(f"输出: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
