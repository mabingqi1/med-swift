from functools import partial
from typing import Any, Dict, Optional


from swift.dataset.loader import DatasetLoader
from swift.dataset import DatasetMeta, ResponsePreprocessor, register_dataset


image_name = "series_zst_path"
report_name = "brain_report"

class MedReportPreprocessor(ResponsePreprocessor):
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        path_image = row[image_name]
        gt_text = row[report_name] if report_name in row else "report"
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


# register_dataset(
#     DatasetMeta(
#         dataset_name="HeadReport-ym160k-train",
#         dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/yimai/ym160k_Raw-aisuv4.3-train.jsonl",
#         preprocess_func=MedReportPreprocessor(),
#         load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
#     )
# )
# register_dataset(
#     DatasetMeta(
#         dataset_name="HeadReport-tt_ym7.5k-test",
#         dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/yimai/tt_ym7.5k_Raw-aisuv4.3-test.jsonl",
#         preprocess_func=MedReportPreprocessor(),
#         load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
#     )
# )
# register_dataset(
#     DatasetMeta(
#         dataset_name="HeadReport-ym127k_v1-ImpressionOnly-train",
#         dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/series_level/yimai/ym127k_v1_RAW-ImpressionOnly-train.jsonl",
#         preprocess_func=MedReportPreprocessor(),
#         load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
#     )
# )
# register_dataset(
#     DatasetMeta(
#         dataset_name="HeadReport-ym127k_v1-StructuredSeries-train",
#         dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/series_level/yimai/ym127k_v1_RAW-StructuredSeries-train.jsonl",
#         preprocess_func=MedReportPreprocessor(),
#         load_function=partial(DatasetLoader.load, load_from_cache_file=False, remove_unused_columns=False)
#     )
# )
register_dataset(
    DatasetMeta(
        dataset_name="TRAIN-CPT-AISU_labelv7-TianTan_YiMai-176k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-TianTan_YiMai-176k.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )   
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B1-YiMai-3k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B1-YiMai-3k.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B2-YiMai-4.9k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-AISU_label_v7-B2-YiMai-4.9k.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-VAL-AISU_label_v7-B1-YiMai-1.8k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/VAL-AISU_label_v7-B1-YiMai-1.8k.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TEST-AISU-label_v7-GoldYiMai-541",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/test_dataset/TEST-AISU-label_v7-GoldYiMai-541.jsonl",
        preprocess_func=MedReportPreprocessor(),
        loader=DatasetLoader,
    )
)