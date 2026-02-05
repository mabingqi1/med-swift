from functools import partial
from typing import Any, Dict, Optional


from swift.llm.dataset.loader import DatasetLoader
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset


image_name = "zst_path"
gt_name = "report"

class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row[image_name]
        gt_text = row[gt_name]
        messages = [
            dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content="<video>Extract findings and impressions from this medical video."),
            dict(role="assistant", content=gt_text)
        ]
        ret = dict(
            messages=messages,
            videos=[path_image],
            data=row
        )
        return ret



register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-tiantan-train",
        dataset_path="/yinghepool/mm-data/report/tiantan/20250926-tiantan10w/tiantan_head_7.9w_meta_stdWindow_clean-train.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-tiantan-test",
        dataset_path="/yinghepool/mm-data/report/tiantan/20250926-tiantan10w/tiantan_head_7.9w_meta_stdWindow_clean-test.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

# 术后
register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-20251202-tiantan-shuhou-train",
        dataset_path="/yinghepool/mm-data/report/shuhou/20251202/tiantan_head_7.9w_meta_stdWindow-only_shuhou-train.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
