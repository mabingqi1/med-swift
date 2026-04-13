from functools import partial
from typing import Any, Dict, Optional


from swift.llm.dataset.loader import DatasetLoader
from swift.llm import DatasetMeta, ResponsePreprocessor, register_dataset


image_name = "path_zst"

class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row[image_name]
        wys = row["part_report_wys"]
        wyg = row["part_report_wyg"]
        gt_text = f"Findings: {wys}\nImpressions: {wyg}"
        messages = [
            dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content="<video>Extract findings and impressions from this medical video."),
            dict(role="assistant", content=gt_text)
        ]
        ret = dict(
            messages=messages,
            videos=[path_image],
            data=row,
            source="head"
        )
        return ret


register_dataset(
    DatasetMeta(
        dataset_name="head-report-e2e-standard-test-20260122-1000",
        dataset_path="/yinghepool/mm-data/report/test-data/Head-CT-test-standard-1000-20260122.jsonl",
        preprocess_func=MedReportPreprocessor(),
        load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)

