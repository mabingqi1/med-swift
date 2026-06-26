from functools import partial
from typing import Any, Dict, Optional


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset


image_name = "zst_path"
report_name = "brain_report"

class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row[image_name] if image_name in row else row["series_zst_path"]
        gt_text = row[report_name] if report_name in row else row["report"]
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

class MedReportInferPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row["path_zst"]
        messages = [
            dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content="<video>Extract findings and impressions from this medical video."),
        ]
        ret = dict(
            messages=messages,
            videos=[path_image],
            data=row
        )
        return ret

register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-tt79k-train",
        dataset_path="/yinghepool/mm-data/report/tiantan/20250926-tiantan10w/tiantan_head_7.9w_meta_stdWindow_clean-train.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-GOLD1k-test",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/structure_aisu/GOLD1k-AISUv3_labelv4.3-test.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldTianTan-710",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldTianTan-710-new_thick.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )
)
