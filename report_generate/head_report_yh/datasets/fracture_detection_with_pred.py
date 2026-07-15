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


class FractureDetectionWithPredPreprocessor(ResponsePreprocessor):
    """大小模型结合的骨折检测预处理器

    训练时: 从GT提取case级别骨折类别作为"小模型预测"
    推理时: 使用小模型的实际推理结果
    """

    # nnUNet标签映射
    LABEL_MAPPING = {
        10: "颅骨骨折",
        11: "面颅骨骨折",
        12: "颅底骨折",
        13: "陈旧性骨折",
        14: "骨肿瘤",
    }

    def __init__(self, use_gt_as_prediction=True):
        """
        Args:
            use_gt_as_prediction: True=训练模式(用GT), False=推理模式(用小模型预测)
        """
        super().__init__()
        self.use_gt_as_prediction = use_gt_as_prediction

    def _format_output(self, items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            lines.append(str(it))
        return "\n\n".join(lines)

    def _extract_fracture_types_from_gt(self, data_aisu: List[Dict]) -> List[str]:
        """从GT提取case级别的骨折类别"""
        fracture_types = []
        fracture_keywords = ["颅骨骨折", "面颅骨骨折", "颅底骨折", "骨肿瘤", "陈旧性骨折"]

        for item in data_aisu:
            aisu = item.get("AIU_AISU", "")
            for keyword in fracture_keywords:
                if keyword in aisu and keyword not in fracture_types:
                    fracture_types.append(keyword)

        return fracture_types

    def _convert_labels_to_classes(self, predicted_labels: List[int]) -> str:
        """将小模型的数字标签转换为文本类别"""
        if not predicted_labels:
            return ""

        fracture_classes = []
        for label in predicted_labels:
            if label in self.LABEL_MAPPING:
                class_name = self.LABEL_MAPPING[label]
                if class_name not in fracture_classes:
                    fracture_classes.append(class_name)

        return "|".join(fracture_classes) if fracture_classes else ""

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # 获取图像路径
        path_image = row.get(image_name_aisu) or row.get('zst_path')
        if not path_image:
            return None

        # 获取GT标注 - 保留所有疾病标注（和原始AISU一样）
        data_aisu = row.get(aisu_report, [])
        if not isinstance(data_aisu, list):
            return None

        # 根据模式选择"小模型预测"的来源
        if self.use_gt_as_prediction:
            # 训练模式：从GT提取case级别的骨折类别作为"小模型预测"
            gt_fracture_types = self._extract_fracture_types_from_gt(data_aisu)
            has_prediction = len(gt_fracture_types) > 0
            predicted_classes = "|".join(gt_fracture_types) if gt_fracture_types else ""
        else:
            # 推理模式：使用小模型的实际推理结果
            small_model_pred = row.get('small_model_prediction', {})
            has_prediction = small_model_pred.get('has_prediction', False)

            # 处理两种格式：predicted_classes(文本) 或 predicted_labels(数字)
            if 'predicted_classes' in small_model_pred:
                # 训练集格式：直接使用文本
                predicted_classes = small_model_pred.get('predicted_classes', '')
            elif 'predicted_labels' in small_model_pred:
                # 验证集格式：将数字标签转换为文本
                predicted_labels = small_model_pred.get('predicted_labels', [])
                predicted_classes = self._convert_labels_to_classes(predicted_labels)
            else:
                predicted_classes = ''

        # 构建response - 包含所有GT标注（不过滤）
        response = self._format_output(data_aisu)

        # 构建query - 根据小模型预测情况添加参考信息
        aisu_list_str = ",".join(KEYWORDS)
        if has_prediction and predicted_classes:
            user_query = (
                f"<video>请分析该头部CT影像，判断是否存在以下疾病类别：{aisu_list_str}；"
                f"参考：小模型预测为{predicted_classes}，请验证是否准确并给出你的判断。"
                '如存在则分别输出疾病的对应结构化描述，如不存在则输出"未见异常"的对应结构化描述。'
            )
        else:
            user_query = (
                f"<video>请分析该头部CT影像，判断是否存在以下疾病类别：{aisu_list_str}；"
                "参考：小模型未检测到骨折，请仔细检查是否存在遗漏。"
                '如存在则分别输出疾病的对应结构化描述，如不存在则输出"未见异常"的对应结构化描述。'
            )

        # 使用messages格式（与head_report_standard_aisu.py一致）
        messages = [
            dict(role="system",
                 content="你是专业医学影像分析助手。请根据影像判断是否存在给定疾病，并输出结构化诊断结果。"),
            dict(role="user", content=user_query),
            dict(role="assistant", content=response)
        ]

        return {
            "messages": messages,
            "videos": [path_image],
            "data": row
        }


# 注册数据集
# 训练集 - 使用GT作为"小模型预测"
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-TRAIN-B1-3k-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/TRAIN-AISU_label_v7-B1-YiMai-3k-v2_with_slice_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=True),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-TRAIN-B2-4.9k-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/TRAIN-AISU_label_v7-B2-YiMai-4.9k-v2_with_slice_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=True),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="HeadReport-TRAIN-AISU_label_v7-B4-TianTan-10k",
        dataset_path="/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/v2.0/TRAIN-CPT-AISU_labelv7-B4-TianTan-10k.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=True),
        loader=DatasetLoader,
    )
)
# 验证集 - 使用小模型的实际推理结果
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-VAL-1.8k-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/VAL-AISU_label_v7-B1-YiMai-1.8k-v2_with_slice_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=False),
        loader=DatasetLoader,
    )
)

# 验证集 - 437数据集（无小模型预测）
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-VAL-437-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/VAL-AISU_label_v7-B2-YiMai-437-v2_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=False),
        loader=DatasetLoader,
    )
)
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-VAL-1.8k-with-GT",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/VAL-AISU_label_v7-B1-YiMai-1.8k-v2_with_slice_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=True),
        loader=DatasetLoader,
    )
)

# 测试集 - 一脉541 v2数据集
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-TEST-YiMai-541-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/TEST-AISU-label_v7-GoldYiMai-541_with_pred_fp_removed.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=False),
        loader=DatasetLoader,
    )
)

# 测试集 - 天坛710 v2数据集
register_dataset(
    DatasetMeta(
        dataset_name="FractureDetection-TEST-TianTan-710-with-pred",
        dataset_path="/yinghepool/luyan_mllm/TianTan-swift4/med-projects/datasets/TEST-AISU-label_v7-GoldTianTan-710-new_thick_with_pred.jsonl",
        preprocess_func=FractureDetectionWithPredPreprocessor(use_gt_as_prediction=False),
        loader=DatasetLoader,
    )
)
