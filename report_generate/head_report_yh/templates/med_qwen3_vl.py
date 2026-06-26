import torch
from typing import List, Literal

import monai.transforms as mtf

from swift.template import register_template
from swift.template.templates.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import Context

from report_generate.head_report_yh.utils.io import read_zst_or_nii
from report_generate.head_report_yh.utils.transform import ResizeOnly


class MedQwen3VLTemplate(Qwen3VLTemplate):
    version = 'med-v3'
    norm_bbox = 'none'


    def replace_tag(self, media_type: Literal['image', 'video'], index: int,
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
            # TODO set to config file
            pixel_mean = 40
            pixel_std = 80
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
            # # TODO if not set uint8?
            # if isinstance(video, torch.Tensor):
            #     video = video.to(torch.uint8)
            
            # set information
            video_metadata = dict(
                fps=fps,
                frames_indices=[i for i in range(len(video))],
                total_num_frames=len(video),
            )
            
            if self.mode == "vllm":
                inputs.videos[index] = video, video_metadata
                tokens = ['<|vision_start|><|video_pad|><|vision_end|>']
            else:
                inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(video_metadata)
                inputs.mm_processor_kwargs['do_sample_frames'] = False
                inputs.videos[index] = video
                tokens = ['<|video_pad|>']
            
            return tokens


    def prepare_generate_kwargs(self, generate_kwargs: dict, *, model=None):
        for name in ["data", "source"]:
            if name in generate_kwargs:
                generate_kwargs.pop(name)
        return generate_kwargs

register_template(QwenTemplateMeta(template_type="med-Qwen3VL", template_cls=MedQwen3VLTemplate))
