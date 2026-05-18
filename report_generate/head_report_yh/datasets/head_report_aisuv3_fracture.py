from functools import partial
from typing import Any, Dict, Optional, List


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset


aisu_report = "structure_aisu_v7"
image_name_aisu = "series_zst_path"
AISU_KEYWORDS = ["骨骼病变软组织病变_颅骨骨折", "骨骼病变软组织病变_颅底骨折", "骨骼病变软组织病变_面颅骨骨折", "骨骼病变软组织病变_骨肿瘤", "骨骼病变软组织病变_陈旧性骨折"]
print(len(AISU_KEYWORDS), "个 AIU_AISU 标签已加载。")

class MedAISUv3Preprocessor(ResponsePreprocessor):
    def _format_output(self, items: List[Dict[str, Any]]) -> str:
      lines = []
      for it in items:
        aiu_aisu = (it.get("AIU_AISU") or "").strip()
        disease = (it.get("疾病") or it.get("disease") or "").strip()
        loc = (it.get("位置") or it.get("location") or "").strip()
        desc = (it.get("描述") or it.get("description") or "").strip()
        lines.append(
            f"【AIU_AISU】{aiu_aisu}\n"
            f"【疾病】{disease}\n"
            f"【位置】{loc}\n"
            f"【描述】{desc}".strip()
        ) if aiu_aisu in AISU_KEYWORDS else ""
      return "\n\n".join(lines)

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row[image_name_aisu]
        aisu_text = row[aisu_report]
        content = self._format_output(aisu_text)
        aisu_list_str = ",".join(AISU_KEYWORDS)
        messages = [
            dict(role="system", 
                 content="你是专业医学影像分析助手。请根据影像判断是否存在给定疾病，并输出结构化诊断结果。"),
            dict(
                role="user", 
                content=f"<video>请分析该头部CT影像，判断是否存在以下疾病类别：{aisu_list_str}；"
                "如存在则分别输出疾病的对应结构化描述，如不存在不需要输出内容。"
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
        dataset_name="HeadReport-AISUv3_labelv7-OnlyFracture2.6k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/sub_aisu_dataset/Fracture-AISUv3_labelv7-train.jsonl",
        preprocess_func=MedAISUv3Preprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISUv3_labelv7-GOLD1.8k-val",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD1.8k-AISUv3_label_v7-val.jsonl",
        preprocess_func=MedAISUv3Preprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-AISUv3_labelv7-GOLD3k-train",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/ch1-GOLD3k-AISUv3_label_v7-train.jsonl",
        preprocess_func=MedAISUv3Preprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)