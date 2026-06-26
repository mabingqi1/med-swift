"""
MedQwen3.5-VL 胸部CT模板

Qwen3.5 vs Qwen3 VL 的区别:
  - image_token_id = 248056 (Qwen3VL: 151655)
  - video_token_id = 248057 (Qwen3VL: 151656)
  - _post_encode 走 Qwen2VLTemplate 的 visual embedding 路径

预处理逻辑与 med_qwen3_vl.py 的 MedQwen3VLTemplate 完全一致。
"""
import torch
import monai.transforms as mtf
from typing import List, Literal
import os

from swift.template.register import register_template
from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import Context

from report_generate.head_report_yh.utils.io import read_zst_or_nii
from report_generate.head_report_yh.utils.transform import ResizeOnly


class MedQwen3_5TemplateHead(Qwen3_5Template):
    """
    颅脑CT专用 Qwen3.5 模板: 标准脑窗 (WL=40, WW=80)
    预处理与 MedQwen3VLTemplate 完全一致。
    """
    version = 'med-v3'
    norm_bbox = 'none'

    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image
        assert media_type in {'image', 'video'}
        kwargs = {'image_patch_size': self.processor.image_processor.patch_size} if self.version == 'med-v3' else {}
        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index]}, **kwargs)
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            # === 与 MedQwen3VLTemplate 完全一致的预处理 ===
            pixel_mean = 40
            pixel_std = 40
            resize_size = (-1, 384, 384)
            spatial_size = (64, 384, 384)
            pad_values = -2000
            fps = 2

            # transform
            transform_train = mtf.Compose([
                ResizeOnly(resize_size, mode='trilinear', align_corners=True, lazy=True),
                mtf.ResizeWithPadOrCrop(spatial_size, constant_values=pad_values, lazy=True),
                mtf.ScaleIntensityRange(a_min=pixel_mean-pixel_std, a_max=pixel_mean+pixel_std, b_min=0, b_max=1, clip=True),
            ])
            transform_eval = transform_train
            transform = transform_train if self.is_training else transform_eval

            # read
            video = read_zst_or_nii(inputs.videos[index])
            video = torch.from_numpy(video[None]).float()
            video = transform(video)[0] * 255
            video = video[:, None].as_tensor().clone()

            # set information
            video_metadata = dict(
                fps=fps,
                frames_indices=[i for i in range(len(video))],
                total_num_frames=len(video),
            )
            inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(video_metadata)
            inputs.mm_processor_kwargs['do_sample_frames'] = False
            tokens = ['<|video_pad|>']
            inputs.videos[index] = video
            return tokens


    def prepare_generate_kwargs(self, generate_kwargs: dict, *, model=None):
        for name in ["data", "source"]:
            if name in generate_kwargs:
                generate_kwargs.pop(name)
        return generate_kwargs

# 注册颅脑模板 (Qwen3.5, thinking 关闭)
register_template(QwenTemplateMeta(
    "med-Qwen3_5-head-standard",
    template_cls=MedQwen3_5TemplateHead,
    default_system=None,
))
