from functools import partial
from typing import Any, Dict, Optional

from swift.llm.dataset.loader import DatasetLoader
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset
from typing import Dict, Any, Optional


class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        image_name = "series_zst_path"
        gt_name = "chest_report_cleaned"
        path_image = row[image_name]
        if row.get(gt_name, None) is None:
            gt_name = "chest_report"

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
        dataset_name="extraction_series_thin_chest_33w_cleaned_remove_slice_digital_train",
        dataset_path="/yinghepool/mm-data/report/chest/split_thin_series_45w-20251104/ms_swft/extraction_series_thin_chest_33w_cleaned_remove_slice_digital_train.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

register_dataset(
    DatasetMeta(
        dataset_name="extraction_series_thin_chest_33w_cleaned_remove_slice_digital_val",
        dataset_path="/yinghepool/mm-data/report/chest/split_thin_series_45w-20251104/ms_swft/extraction_series_thin_chest_33w_cleaned_remove_slice_digital_val.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
