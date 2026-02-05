from functools import partial
from typing import Any, Dict, Optional

from swift.llm.dataset.loader import DatasetLoader
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset
from typing import Dict, Any, Optional


class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        image_name = "zst_path"
        gt_name = "report"
        path_image = row[image_name]
        if row.get(gt_name, None) is None:
            gt_name = "report"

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
        dataset_name="CT_RATE_train",
        dataset_path="/yinghepool/mm-data/report/ct-rate/train_merged.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

register_dataset(
    DatasetMeta(
        dataset_name="CT_RATE_test",
        dataset_path="/yinghepool/mm-data/report/ct-rate/validation_merged.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
