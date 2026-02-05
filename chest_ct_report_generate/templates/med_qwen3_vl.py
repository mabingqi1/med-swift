import os
import random

import torch
from typing import List, Literal
import monai.transforms as mtf
from swift.llm import register_template
from swift.llm.template.template.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.llm.template.template_inputs import StdTemplateInputs
from swift.llm.template.utils import Context

from med_swift.utils.io import read_zst_or_nii

from med_swift.utils.transform import (
    window_to_level_min_max,
    ResizeOnly,
    UniformSampleZ,
)
from med_swift.utils.vis import save_frames_3windows_with_index



LUNG_WINDOW_MIN, LUNG_WINDOW_MAX = window_to_level_min_max(1500, -600)
Mediastinal_WINDOW_MIN, Mediastinal_WINDOW_MAX = window_to_level_min_max(350, 40)
BONE_WINDOW_MIN, BONE_WINDOW_MAX = window_to_level_min_max(1600, 500)
FPS_MAX_FRAMES = int(float(os.environ.get('FPS_MAX_FRAMES', 256)))
MED_IMAGE_SIZE = int(float(os.environ.get('MED_IMAGE_SIZE', 384)))
resize_size = (-1, MED_IMAGE_SIZE, MED_IMAGE_SIZE)
fps = 2


def medical_imgae_process(
    image_path: str, 
    window_list: list = [
        ('lung', LUNG_WINDOW_MIN, LUNG_WINDOW_MAX), 
        ('mediastinal', Mediastinal_WINDOW_MIN, Mediastinal_WINDOW_MAX), 
        ('bone', BONE_WINDOW_MIN, BONE_WINDOW_MAX)
    ]
) -> torch.Tensor:
    # TODO set to config file
    target_z = FPS_MAX_FRAMES
    transform_image = mtf.Compose([
        ResizeOnly(resize_size, mode='trilinear', align_corners=True, lazy=True),
        UniformSampleZ(target_z),
    ])
    
    # 读取影像
    video = read_zst_or_nii(image_path)
    video = torch.from_numpy(video.copy()[None])
    video = transform_image(video)

    # 分别应用多个窗型
    window_videos = []
    for _, w_min, w_max in window_list:
        window_video = mtf.ScaleIntensityRange(a_min=w_min, a_max=w_max, b_min=0, b_max=1, clip=True)(video) * 255
        window_videos.append(window_video[0][:, None])
    
    # merge to video
    video = torch.cat(window_videos, dim=1).as_tensor().clone()
    return video



class MedQwen3VLTemplateBase(Qwen3VLTemplate):
    version = 'med-v3'
    norm_bbox = 'none'

    def __init__(
        self, *args, 
        window_list: list = [
            ('lung', LUNG_WINDOW_MIN, LUNG_WINDOW_MAX), 
            ('mediastinal', Mediastinal_WINDOW_MIN, Mediastinal_WINDOW_MAX),
            ('bone', BONE_WINDOW_MIN, BONE_WINDOW_MAX)
        ], **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.window_list = window_list


    def replace_tag(self, media_type: Literal['image', 'video', 'audio'], index: int,
                    inputs: StdTemplateInputs) -> List[Context]:
        from qwen_vl_utils import fetch_image, fetch_video
        assert media_type in {'image', 'video'}
        kwargs = {'image_patch_size': self.processor.image_processor.patch_size} if self.version == 'med-v3' else {}

        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index]}, **kwargs)
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
            
        else:
            # conver medical image to video
            video = medical_imgae_process(
                inputs.videos[index], 
                window_list=self.window_list
            )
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


class MedQwen3VLTemplateMultiWL(MedQwen3VLTemplateBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, 
                        window_list=[
                            ('lung', LUNG_WINDOW_MIN, LUNG_WINDOW_MAX), 
                            ('mediastinal', Mediastinal_WINDOW_MIN, Mediastinal_WINDOW_MAX),
                            ('bone', BONE_WINDOW_MIN, BONE_WINDOW_MAX)
                        ],
                        **kwargs)



register_template(QwenTemplateMeta(
    template_type="med-Qwen3VL-multi-channel-wl",
    template_cls=MedQwen3VLTemplateMultiWL
))
