from functools import partial
from typing import Any, Dict, Optional, List


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset



aisu_report = "structure_aisu_v7"
image_name_aisu = "series_zst_path"
aisu_label_path = '/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/label_v7.txt'
with open(aisu_label_path, "r", encoding="utf-8") as f:
    KEYWORDS = [line.strip() for line in f.readlines() if "无效" not in line]
print(len(KEYWORDS), "个 AIU_AISU 标签已加载。")


class MedAISUv4Preprocessor(ResponsePreprocessor):
    def _format_output(self, items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            it['AIU_AISU'] = it['AIU_AISU'].replace('(非明确)', '')
            lines.append(str(it))
        return "\n\n".join(lines)

    def _get_image_path(self, row: Dict[str, Any]) -> str:
        return row.get(image_name_aisu) or row["zst_path"]

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = self._get_image_path(row)
        aisu_text = row[aisu_report] if aisu_report in row else row["structured_aisu"]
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
"""
TEST Dataset
"""
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldYiMai-541-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldYiMai-541-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldTianTan-710-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldTianTan-710-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-YiMai-313",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU_label_v7-YiMai-313.jsonl",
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
        dataset_name="HeadReport-VAL-AISU_label_v7-B1-YiMai-1.8k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B1-YiMai-1.8k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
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
        dataset_name="HeadReport-VAL-AISU_label_v7-B2-YiMai-437-v2",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B2-YiMai-437-v2.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B3-YiMai_Fracture-1.4k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B3-YiMai_Fracture-1.4k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B4-TianTan-10k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-B4-TianTan-10k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B5-TianTan-10k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v3.0/TRAIN-AISU_label_v7-B5-TianTan-10k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
