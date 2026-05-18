from functools import partial
from typing import Any, Dict, Optional, List
import json

from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset

aisu_report = "structure_aisu"
image_name_aisu = "series_zst_path"
brain_report = "brain_report"
aisu_label_path = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v5.txt"

with open(aisu_label_path, "r", encoding="utf-8") as f:
    AISU_KEYWORDS = [line.split("_")[-1].strip() for line in f.readlines() if line.strip() and "无效" not in line]
print(len(AISU_KEYWORDS), "个 AIU_AISU 标签已加载。")

class MedAISUv3COTPreprocessor(ResponsePreprocessor):
    def _parse_structure(self, raw: Any) -> List[Dict[str, Any]]:
        if raw is None:
            return []
        if isinstance(raw, list):
            return raw
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return []
            try:
                return json.loads(raw)
            except Exception:
                return []
        return []

    def _format_cot(self, items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            aisu = (it.get("aisu") or "").strip()
            disease = (it.get("疾病") or "").strip()
            loc = (it.get("位置") or "").strip()
            desc = (it.get("描述") or "").strip()
            lines.append(
                f"【AISU】{aisu}\n"
                f"【疾病】{disease}\n"
                f"【位置】{loc}\n"
                f"【描述】{desc}".strip()
            )
        return "\n\n".join(lines)

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row.get(image_name_aisu)
        if not path_image:
            return None

        struct_items = self._parse_structure(row.get(aisu_report, []))
        cot_text = self._format_cot(struct_items)
        final_report = (row.get(brain_report) or "").strip()

        aisu_list_str = "、".join(AISU_KEYWORDS)

        messages = [
            dict(
                role="system",
                content="你是专业医学影像分析助手。请根据影像判断是否存在给定疾病，先给出思维过程，再输出最终影像学报告。"
            ),
            dict(
                role="user",
                content=(
                    f"<video>请分析该头部CT影像，判断是否存在以下疾病类别：{aisu_list_str}。\n"
                    "请先输出基于结构化疾病信息的思维过程，再输出最终影像学报告。"
                ),
            ),
            dict(
                role="assistant",
                content=f"<think>\n{final_report}\n</think>\n{cot_text}"
            ),
        ]

        return dict(
            messages=messages,
            videos=[path_image],
            data=row
        )


register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-COT-AISUv3_labelv4.3-tt_ym8k-test",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/tt_ym8k-AISUv3_labelv4.3-test.jsonl",
        preprocess_func=MedAISUv3COTPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-COT-AISUv3_labelv4.3-tt_ym187k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/tt_ym187k-AISUv3_labelv4.3-train.jsonl",
        preprocess_func=MedAISUv3COTPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-COT-AISUv3_labelv4.3-GOLD1k-test",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/GOLD1k-AISUv3_labelv4.3-test.jsonl",
        preprocess_func=MedAISUv3COTPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)