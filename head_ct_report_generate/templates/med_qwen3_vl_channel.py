import torch
from collections import namedtuple
from typing import List, Literal, Tuple

import monai.transforms as mtf

from swift.llm import register_template
from swift.llm.template.template.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.llm.template.template_inputs import StdTemplateInputs
from swift.llm.template.utils import Context

from med_swift.utils.io import read_zst_or_nii
from med_swift.utils.transform import ResizeOnly

Window = namedtuple('Window', ["mean", "std"])

WINDOW_LIST = [
    Window(mean=40, std=40),
    Window(mean=500, std=800),
    Window(mean=40, std=150),
]


def apply_windown_and_combine_channel(image: torch.Tensor, window_list: List[Window]):
    assert len(window_list) < 4
    ret = []
    for window in window_list:
        ret.append(((image - window.mean) / window.std).clip(0, 1))
    return torch.cat(ret, dim=0)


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
            resize_size = (-1, 384, 384)
            spatial_size = (64, 384, 384)
            pad_values = 0
            fps = 2
            
            # transform
            transform_train = mtf.Compose([
                ResizeOnly(resize_size, mode='trilinear', align_corners=True, lazy=True),
                mtf.ResizeWithPadOrCrop(spatial_size, constant_values=pad_values, lazy=True),
            ])
            transform_eval = transform_train
            transform = transform_train if self.is_training else transform_eval
            
            # read
            video = read_zst_or_nii(inputs.videos[index])
            video = torch.from_numpy(video[None]).float()
            # 3,z,y,x
            video = apply_windown_and_combine_channel(video, WINDOW_LIST)
            video = transform(video) * 255
            video = video.permute(1,0,2,3).as_tensor().clone()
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


register_template(QwenTemplateMeta(template_type="med-Qwen3VL-channel", template_cls=MedQwen3VLTemplate))
