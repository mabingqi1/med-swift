from functools import partial
from typing import Any, Dict, Optional, List


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset



aisu_report = "structure_aisu_v7"
image_name_aisu = "series_zst_path"
aisu_label_path = '/yinghepool/luyan_mllm/aisu_extract/med-swift/med_swift/datasets/label唯一值列表_v7.txt'
with open(aisu_label_path, "r", encoding="utf-8") as f:
    KEYWORDS = [line.strip() for line in f.readlines() if "无效" not in line]
print(len(KEYWORDS), "个 AIU_AISU 标签已加载。")


class MedAISUv4Preprocessor(ResponsePreprocessor):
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

register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-YiMai-541-AISU_labelv7-test",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-GoldYiMai_AISUv3_label_v7.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-tt_ym176k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )   
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-GOLD1.8k-val",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD1.8k-AISUv3_label_v7-val.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-GOLD3k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD3k-AISUv3_label_v7-train.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-batch2_GOLD5.3k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch2-GOLD5.3k-AISU-label_v7-train.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-batch2_GOLD437-val",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch2-GOLD437-AISU-label_v7-val.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)


"""
sub aisu
"""

register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-176k_sample8k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train-sample8k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-176k_sample5k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train-sample5k.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISU_labelv7-176k_sample1k_pos-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/tt_ym176k-AISUv3_labelv7-FilterContrastAndCTA-train-sample1k_pos.jsonl",
        preprocess_func=MedAISUv4Preprocessor(),
        loader=DatasetLoader,
    )
)
