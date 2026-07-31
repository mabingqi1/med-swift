import re
import json
import random
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, Optional, List
from xml.etree import ElementTree as ET
from zipfile import ZipFile


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset



aisu_report = "structure_aisu_v7"
image_name_aisu = "series_zst_path"
aisu_label_path = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/颅脑核心定义表v7-重要性排序版.xlsx'
GRADE_ORDER = ("A", "B", "C", "D", "E")
GRADE_RANK = {grade: idx for idx, grade in enumerate(GRADE_ORDER)}


def _xlsx_col_idx(cell_ref: str) -> int:
    col = ""
    for ch in cell_ref:
        if ch.isalpha():
            col += ch.upper()
        else:
            break
    idx = 0
    for ch in col:
        idx = idx * 26 + ord(ch) - ord("A") + 1
    return idx - 1


def _read_xlsx_rows(xlsx_path: str) -> List[List[str]]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows: List[List[str]] = []

    with ZipFile(xlsx_path) as zf:
        names = zf.namelist()
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", ns):
                texts = [t.text or "" for t in si.findall(".//a:t", ns)]
                shared_strings.append("".join(texts))

        sheet_names = sorted(
            name for name in names
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )
        if not sheet_names:
            raise ValueError(f"xlsx 中未找到 worksheet: {xlsx_path}")

        sheet = ET.fromstring(zf.read(sheet_names[0]))

        def cell_text(cell: ET.Element) -> str:
            cell_type = cell.attrib.get("t")
            value = cell.find("a:v", ns)
            if value is None:
                inline = cell.find("a:is", ns)
                if inline is None:
                    return ""
                return "".join(t.text or "" for t in inline.findall(".//a:t", ns))
            text = value.text or ""
            if cell_type == "s":
                return shared_strings[int(text)]
            return text

        for row in sheet.findall(".//a:sheetData/a:row", ns):
            values: Dict[int, str] = {}
            for cell in row.findall("a:c", ns):
                values[_xlsx_col_idx(cell.attrib["r"])] = cell_text(cell).strip()
            if values:
                max_idx = max(values)
                rows.append([values.get(idx, "") for idx in range(max_idx + 1)])

    return rows


def load_aisu_labels_from_xlsx(xlsx_path: str) -> tuple[List[str], Dict[str, str]]:
    rows = _read_xlsx_rows(xlsx_path)
    labels_by_grade: Dict[str, List[str]] = defaultdict(list)
    label_to_grade: Dict[str, str] = {}
    seen = set()

    for row in rows[1:]:
        if len(row) < 3:
            continue
        label = row[0].strip()
        grade = row[2].strip().upper()
        if not label or "无效" in label or grade not in GRADE_RANK or label in seen:
            continue
        labels_by_grade[grade].append(label)
        label_to_grade[label] = grade
        seen.add(label)

    labels = [
        label
        for grade in GRADE_ORDER
        for label in labels_by_grade.get(grade, [])
    ]
    return labels, label_to_grade


KEYWORDS, AISU_GRADE_MAP = load_aisu_labels_from_xlsx(aisu_label_path)
print(len(KEYWORDS), "个 AIU_AISU 标签已按 A/B/C/D/E 分级顺序加载。")


class MedAISUv4Preprocessor(ResponsePreprocessor):
    def _sort_items_by_grade(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grouped_items: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        unknown_rank = len(GRADE_ORDER)

        for item in items:
            aiu_aisu = str(item.get("AIU_AISU", "")).strip()
            grade = AISU_GRADE_MAP.get(aiu_aisu)
            rank = GRADE_RANK.get(grade, unknown_rank)
            grouped_items[rank].append(item)

        sorted_items: List[Dict[str, Any]] = []
        for rank in range(unknown_rank + 1):
            grade_items = grouped_items.get(rank, [])
            if len(grade_items) > 1 and random.random() < 0.5:
                grade_items = list(grade_items)
                random.shuffle(grade_items)
            sorted_items.extend(grade_items)

        return sorted_items

    def _format_output(self, items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            lines.append(str(it))
        return "\n\n".join(lines)

    def _get_image_path(self, row: Dict[str, Any]) -> str:
        return row.get(image_name_aisu) or row["zst_path"]

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = self._get_image_path(row)
        aisu_text = row[aisu_report] if aisu_report in row else row["structured_aisu"]
        # text aug
        if isinstance(aisu_text, list):
            aisu_text = self._sort_items_by_grade(list(aisu_text))
            
        content = self._format_output(aisu_text)
        aisu_list_str = ",".join(KEYWORDS)
        messages = [
            dict(role="system", 
                 content="你是专业医学影像分析助手。请根据影像判断是否存在给定疾病，并输出结构化诊断结果。"),
            dict(
                role="user", 
                content=f"<video>请分析该头部CT影像，判断是否存在以下疾病类别：{aisu_list_str}；"
                "如存在则分别输出疾病的对应结构化描述，如不存在则输出“未见异常”的对应结构化描述。"
                ),
            dict(role="assistant", content=content)
        ]

        ret = dict(
            messages=messages,
            videos=[path_image],
            data=row
        )

        return ret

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

"""
TEST Dataset
"""
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldYiMai-541",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldYiMai-541.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldTianTan-710",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldTianTan-710-new_thick.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
"""
CPT Dataset
"""
register_dataset(
    DatasetMeta(
        dataset_name="TRAIN-CPT-AISU_labelv7-TianTan_YiMai-176k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan_YiMai-176k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )   
)
register_dataset(
    DatasetMeta(
        dataset_name="TRAIN-CPT-AISU_labelv7-TianTan-79k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan-79k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )   
)
"""
SFT Dataset
"""
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-VAL-AISU_label_v7-B1-YiMai-1.8k-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B1-YiMai-1.8k-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B1-YiMai-3k-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B1-YiMai-3k-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B2-YiMai-4.9k-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B2-YiMai-4.9k-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-VAL-AISU_label_v7-B2-YiMai-437",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B2-YiMai-437.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-VAL-AISU_label_v7-B3-YiMai_Fracture-1.4k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B3-YiMai_Fracture-1.4k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
