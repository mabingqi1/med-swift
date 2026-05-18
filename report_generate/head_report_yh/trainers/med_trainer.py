# Copyright (c) Alibaba, Inc. and its affiliates.
"""
med-swift 自定义 Trainer。
继承 ms-swift 的 Seq2SeqTrainer, 后续所有训练相关的自定义逻辑均可在此文件中扩展。

当前初始化 KeywordsMetrics 替代原有 Metric。
"""
from swift.trainers import Seq2SeqTrainer as _SwiftSeq2SeqTrainer
from med_swift.utils.metric import get_compute_metrics, preprocess_logits_for_metrics
from swift.utils import get_logger

logger = get_logger()


class MedSeq2SeqTrainer(_SwiftSeq2SeqTrainer):
    """
    med-swift 自定义 Trainer
    在 ms-swift Seq2SeqTrainer 基础上：
      - 替换 ComputeMetrics 为支持 AISU 关键词指标的版本
      - 后续可在此继续扩展（自定义 loss、回调、日志等）
    """

    def __init__(self, *args, **kwargs):
        logger.warning("已加载自定义 MedSeq2SeqTrainer !")
        super().__init__(*args, **kwargs)
        predict_with_generate: bool = getattr(self.args, "predict_with_generate", False)
        self.compute_metrics = get_compute_metrics(
            self.tokenizer,
            predict_with_generate=predict_with_generate,
        )
        self.preprocess_logits_for_metrics = (
            None if predict_with_generate
            else preprocess_logits_for_metrics
        )
        logger.warning("| MedSeq2SeqTrainer | 已加载自定义 KeywordsMetrics !")

    # ------------------------------------------------------------------
    # 以下是其他的trainer中的可自定义方法示例，按需覆盖实现即可。
    # ------------------------------------------------------------------

    # def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
    #     """自定义 loss，例如加入对比学习损失。"""
    #     loss = super().compute_loss(model, inputs, return_outputs, **kwargs)
    #     return loss

    # def training_step(self, model, inputs, num_items_in_batch=None):
    #     """自定义训练步骤。"""
    #     return super().training_step(model, inputs, num_items_in_batch)

    # def evaluation_loop(self, *args, **kwargs):
    #     """自定义评估循环。"""
    #     return super().evaluation_loop(*args, **kwargs)

    # def log(self, logs: dict, *args, **kwargs):
    #     """自定义日志输出。"""
    #     super().log(logs, *args, **kwargs)


import swift.trainers as _trainers_module

_trainers_module.Seq2SeqTrainer = MedSeq2SeqTrainer

