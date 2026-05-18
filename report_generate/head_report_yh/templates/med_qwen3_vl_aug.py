import torch
from typing import List, Literal

import monai.transforms as mtf

from swift.template import register_template
from swift.template.templates.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import Context

from med_swift.utils.io import read_zst_or_nii
from med_swift.utils.transform import ResizeOnly, ThreeWindowOnChannel, ThreeWindowOnWidth, RandCropResize3D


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
            resize_size = (-1, 384, 384)
            spatial_size = (64, 384, 384)
            pad_values = -2000
            fps = 2
            # 窗宽窗位
            brain_pixel_mean = 40
            brain_pixel_std = 40
            # bone_pixel_mean = 500
            # bone_pixel_std = 800
            # soft_tissue_pixel_mean = 40
            # soft_tissue_pixel_std = 200
            
            # transform
            transform = mtf.Compose([
                RandCropResize3D(spatial_size=resize_size, 
                                 min_scale=0.75, max_scale=1.0, 
                                 mode='trilinear', 
                                 align_corners=True),
                mtf.ScaleIntensityRange(a_min=brain_pixel_mean-brain_pixel_std, a_max=brain_pixel_mean+brain_pixel_std, b_min=0, b_max=1, clip=True),
                # ResizeOnly(resize_size, mode='trilinear', align_corners=True, lazy=True),
                # mtf.ResizeWithPadOrCrop(spatial_size, constant_values=pad_values, lazy=True),
                # ThreeWindowOnWidth(
                #     window1=(brain_pixel_mean, brain_pixel_std),
                #     window2=(bone_pixel_mean, bone_pixel_std),
                #     window3=(soft_tissue_pixel_mean, soft_tissue_pixel_std)
                # ),
            ])
            
            # read
            video = read_zst_or_nii(inputs.videos[index])
            video = torch.from_numpy(video[None]).float()
            video = transform(video)
            # 转换为 [D, C, H, W] 格式
            video = video * 255
            video = video.permute(1, 0, 2, 3).as_tensor().clone()  # [D, C, H, W]
            # set information
            video_metadata = dict(
                fps=fps,
                frames_indices=[i for i in range(len(video))],
                total_num_frames=len(video),
            )
            inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(video_metadata)
            inputs.mm_processor_kwargs['do_sample_frames'] = False
            tokens = ['<|video_pad|>']
            # # TODO if not set uint8?
            # if isinstance(video, torch.Tensor):
            #     video = video.to(torch.uint8)
            inputs.videos[index] = video
            return tokens


register_template(QwenTemplateMeta(template_type="med-Qwen3VL", template_cls=MedQwen3VLTemplate))
