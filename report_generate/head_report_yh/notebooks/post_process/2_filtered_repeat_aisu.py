import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, Tuple


BASE_INPUT_PATH = Path(
    "/yinghepool/mabingqi/med-projects/exps/v1.1/"
    "HeadReportAISUv4_CPT-176k_SFT-9k-v2/v1/output/inference/"
    "HeadReport-VAL-AISU_label_v7-B1-YiMai-1.8k-v2/"
    "infer_results-checkpoint-600.jsonl"
)
INPUT_PATH = Path(f"{BASE_INPUT_PATH.parent}/{BASE_INPUT_PATH.stem}_1-merge_aisu{BASE_INPUT_PATH.suffix}")
OUTPUT_PATH = Path(f"{BASE_INPUT_PATH.parent}/{BASE_INPUT_PATH.stem}_2-filtered_repeat_aisu{BASE_INPUT_PATH.suffix}")

PRED_FIELD = "pred_llm"


def split_pred_items(pred_llm: str):
    return [part.strip() for part in re.split(r"\n\s*\n", pred_llm.replace("\r", "")) if part.strip()]


def try_parse_one(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except Exception:
        pass

    try:
        return json.loads(text)
    except Exception:
        return None


def filter_repeat_aisu(pred_llm: Any) -> Tuple[Any, int, int]:
    if not isinstance(pred_llm, str):
        return pred_llm, 0, 0

    parts = split_pred_items(pred_llm)
    if not parts:
        return pred_llm, 0, 0

    seen = set()
    kept = []
    dropped = 0
    parse_failed = 0

    for part in parts:
        parsed = try_parse_one(part)
        if not isinstance(parsed, dict):
            kept.append(part)
            parse_failed += 1
            continue

        key = (
            str(parsed.get("AIU_AISU", "")).strip(),
            str(parsed.get("disease", "")).strip(),
            str(parsed.get("location", "")).strip(),
            str(parsed.get("description", "")).strip(),
        )
        if key in seen:
            dropped += 1
            continue

        seen.add(key)
        kept.append(part)

    return "\n\n".join(kept), dropped, parse_failed


def process_entry(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int]:
    entry[PRED_FIELD], dropped, parse_failed = filter_repeat_aisu(entry.get(PRED_FIELD))
    return entry, dropped, parse_failed


def main() -> None:
    total = 0
    total_dropped = 0
    total_parse_failed = 0

    with INPUT_PATH.open("r", encoding="utf-8") as fin, OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue

            entry = json.loads(line)
            entry, dropped, parse_failed = process_entry(entry)
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

            total += 1
            total_dropped += dropped
            total_parse_failed += parse_failed

    print(f"读取 {total} 条")
    print(f"{PRED_FIELD} 删除四字段完全一致的重复结构化项 {total_dropped} 条")
    print(f"{PRED_FIELD} 未解析为 dict 的结构化项 {total_parse_failed} 条，已保留")
    print(f"输出: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
