from functools import partial
from typing import Any, Dict, Optional


from swift.llm.dataset.loader import DatasetLoader
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset


image_name = "series_zst_path"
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
        dataset_name="head-report-e2e-20251031-yimai-train-balance",
        dataset_path="/yinghepool/mm-data/report/head/20251031/yimai_brain_window_depth_30w_filtered-balance-train-V1.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-20251031-yimai-test",
        dataset_path="/yinghepool/mm-data/report/head/20251024-yimai/head_report-20251024-yimai-21w-no_structed-test.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-20251202-yimai-shuhou-train",
        dataset_path="/yinghepool/mm-data/report/shuhou/20251202/yimai_brain_window_depth_30w_filtered-only_shuhou-train.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
