from typing import List, Literal, Optional

import torch
import torch.nn.functional as F
from torch import nn

from swift.utils import get_logger
from swift.loss import loss_map

logger = get_logger()

# 扩展 LossType
LossType = Literal['loss_scale', 'focal']


def focal_loss_func(outputs,
                    labels,
                    loss_scale: Optional[torch.Tensor] = None,
                    num_items_in_batch=None,
                    gamma: float = 2.0,
                    alpha: Optional[float] = 0.25,
                    **kwargs
                    ):
    """
    Focal Loss 实现，用于处理类别不平衡问题。
    
    Args:
        outputs: 模型输出，包含 logits
        labels: 标签张量
        loss_scale: 可选的损失缩放因子
        num_items_in_batch: 批次中的样本数量
        gamma: 聚焦参数，默认为 2.0，越大对简单样本的惩罚越大
        alpha: 类别权重，默认为 0.25，越小对正样本的权重越小，适用于正负样本不平衡的情况
    
    Returns:
        计算得到的 focal loss
    """
    logits = outputs.logits
    device = logits.device
    # 展开 logits 和 labels
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    shift_labels = shift_labels.view(-1)
    
    # 创建有效标签的 mask (labels != -100)
    valid_mask = shift_labels != -100
    
    if not valid_mask.any():
        # 如果没有有效标签，返回零损失
        return torch.tensor(0.0, device=device, requires_grad=True)
    
    # 只对有效位置计算损失
    valid_logits = shift_logits[valid_mask]
    valid_labels = shift_labels[valid_mask]
    
    # 计算 log softmax 和 softmax
    log_probs = F.log_softmax(valid_logits, dim=-1)
    probs = torch.exp(log_probs)
    
    # 获取目标类别的概率
    # 使用 gather 获取正确类别的概率
    target_log_probs = log_probs.gather(dim=-1, index=valid_labels.unsqueeze(-1)).squeeze(-1)
    target_probs = probs.gather(dim=-1, index=valid_labels.unsqueeze(-1)).squeeze(-1)
    
    # 计算 focal weight: (1 - p_t)^gamma
    focal_weight = (1 - target_probs) ** gamma
    
    # 计算 focal loss: -alpha * (1 - p_t)^gamma * log(p_t)
    focal_loss = -alpha * focal_weight * target_log_probs
    
    # 应用 loss_scale
    if loss_scale is not None:
        shift_loss_scale = loss_scale[..., 1:].contiguous().view(-1)
        valid_loss_scale = shift_loss_scale[valid_mask]
        focal_loss = focal_loss * valid_loss_scale
    
    # 计算最终损失
    if num_items_in_batch is not None:
        loss = focal_loss.sum() / num_items_in_batch  # 对齐ms内部的ce计算方式
    else:
        loss = focal_loss.mean()
    
    return loss

loss_map['focal_loss'] = focal_loss_func

def get_focal_loss_func(gamma: float = 2.0, alpha: Optional[float] = None):
    """
    获取配置好参数的 focal loss 函数。
    
    Args:
        gamma: 聚焦参数，默认为 2.0
        alpha: 类别权重，可选
    
    Returns:
        配置好的 focal loss 函数
    """
    def _focal_loss_func(outputs, labels, loss_scale=None, num_items_in_batch=None):
        return focal_loss_func(outputs, labels, loss_scale, num_items_in_batch, gamma, alpha)
    
    return _focal_loss_func