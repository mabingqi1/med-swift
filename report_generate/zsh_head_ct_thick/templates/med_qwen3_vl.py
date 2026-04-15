import os
import torch
from collections import namedtuple
from typing import List, Literal, Tuple

import monai.transforms as mtf

from swift.template import register_template
from swift.template.templates.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import Context

from med_swift.utils.io import read_zst_or_nii
from med_swift.utils.transform import ResizeOnly

Window = namedtuple('Window', ["mean", "std"])

WINDOW_LIST_HEAD = [
    Window(mean=40, std=40),
    Window(mean=500, std=800),
    Window(mean=40, std=150),
]

XYSIZE = int(os.environ.get("XYSIZE", "384"))
SPATIAL_SIZE = (-1, XYSIZE, XYSIZE)
ZSIZE = int(os.environ.get("ZSIZE", "128"))
PAD_VALUE = 0
FPS = 2


def apply_windown_and_combine_channel(image: torch.Tensor, window_list: List[Window]):
    assert len(window_list) < 4
    ret = []
    for window in window_list:
        ret.append(((image - (window.mean - window.std)) / (window.std * 2)).clip(0, 1))
    return torch.cat(ret, dim=0)



def transform(image: torch.Tensor, window_list: List[Window], z_size: int=128) -> torch.Tensor:
    """
        image: 1, zyx
    """
    # 3, zyx
    image = apply_windown_and_combine_channel(image, window_list)
    # 3, zyx
    image = ResizeOnly(SPATIAL_SIZE, mode='trilinear', align_corners=True, lazy=False)(image).as_tensor().clone()
    # z, 3, yx
    image = image.permute(1,0,2,3)
    if image.shape[0] < z_size:
        if image.shape[0] % 2 == 1:
            image = torch.cat([image, image[-1:]], dim=0)
    else:
        z_picked = torch.linspace(0, image.shape[0] - 1, steps=z_size, dtype=torch.long)
        image = image[z_picked]
    return image
    

class MedQwen3VLTemplate(Qwen3VLTemplate):
    """ 大于128的平均采样到128，小于128的保留原大小（取偶数）
    """
    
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
            # read
            video = read_zst_or_nii(inputs.videos[index])
            # 1, zyx
            video = torch.from_numpy(video[None]).float()
            # z, 3, yx
            video = transform(video, WINDOW_LIST_HEAD, ZSIZE)
            # z, 3, yx
            video = video * 255
            
            # # TODO if not set uint8?
            # if isinstance(video, torch.Tensor):
            #     video = video.to(torch.uint8)
            
            # set information
            video_metadata = dict(
                fps=FPS,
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


register_template(QwenTemplateMeta(template_type="med-Qwen3VL-channel", template_cls=MedQwen3VLTemplate))
