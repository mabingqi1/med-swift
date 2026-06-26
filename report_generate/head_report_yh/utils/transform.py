import numpy as np
import torch

import monai.transforms as mtf
from monai.transforms.spatial.array import (
    Sequence, InterpolateMode, DtypeLike, 
    MetaTensor, get_equivalent_dtype, resize
)


class ResizeOnly(mtf.Resize):
    def __init__(
        self,
        spatial_size: Sequence[int] | int,
        mode: str = InterpolateMode.AREA,
        align_corners: bool | None = None,
        anti_aliasing: bool = False,
        anti_aliasing_sigma: Sequence[float] | float | None = None,
        dtype: DtypeLike | torch.dtype = torch.float32,
        lazy: bool = False,
    ) -> None:
        super().__init__(
            spatial_size,
            mode=mode, align_corners=align_corners,
            anti_aliasing=anti_aliasing, anti_aliasing_sigma=anti_aliasing_sigma,
            dtype=dtype, lazy=lazy
        )
        
    def __call__(
        self,
        img: torch.Tensor,
        mode: str | None = None,
        align_corners: bool | None = None,
        anti_aliasing: bool | None = None,
        anti_aliasing_sigma: Sequence[float] | float | None = None,
        dtype: DtypeLike | torch.dtype = None,
        lazy: bool | None = None,
    ) -> torch.Tensor:
        anti_aliasing = self.anti_aliasing if anti_aliasing is None else anti_aliasing
        anti_aliasing_sigma = self.anti_aliasing_sigma if anti_aliasing_sigma is None else anti_aliasing_sigma

        input_ndim = img.ndim - 1  # spatial ndim

        img_size = img.peek_pending_shape() if isinstance(img, MetaTensor) else img.shape[1:]
        sp_size = []
        for isize, s_size in zip(img_size, self.spatial_size):
            if s_size <= 0:
                sp_size.append(isize)
            else:
                sp_size.append(s_size)

        _mode = self.mode if mode is None else mode
        _align_corners = self.align_corners if align_corners is None else align_corners
        _dtype = get_equivalent_dtype(dtype or self.dtype or img.dtype, torch.Tensor)
        lazy_ = self.lazy if lazy is None else lazy
        return resize(  # type: ignore
            img,
            tuple(int(_s) for _s in sp_size),
            _mode,
            _align_corners,
            _dtype,
            input_ndim,
            anti_aliasing,
            anti_aliasing_sigma,
            lazy_,
            self.get_transform_info(),
        )


# 自定义变换：当z轴深度大于80时均匀抽取80层
class UniformSampleZ(mtf.Transform):
    def __init__(self, target_depth=80):
        self.target_depth = target_depth
    def __call__(self, img):
        # 假设输入形状为 (C, D, H, W) 或 (D, H, W)
        depth = img.shape[1]
        indices = np.linspace(0, depth - 1, self.target_depth, dtype=int)
        img = img[:, indices, :, :]
        # print(img.shape)
        return img


def window_to_level_min_max(window_width, window_level):
    """将窗宽和窗位转换为对应的ct_min和ct_max值"""
    ct_min = window_level - (window_width / 2)
    ct_max = window_level + (window_width / 2)
    return ct_min, ct_max


class ThreeWindowOnChannel(mtf.Transform):
    """
    应用三个不同的窗口归一化并在通道维度拼接
    """
    def __init__(
        self,
        window1: tuple[float, float] = (40, 40),
        window2: tuple[float, float] = (500, 800),
        window3: tuple[float, float] = (40, 200),
    ) -> None:
        super().__init__()
        
        window1_mean, window1_std = window1
        self.window1_transform = mtf.ScaleIntensityRange(
            a_min=window1_mean - window1_std,
            a_max=window1_mean + window1_std,
            b_min=0, b_max=1, clip=True
        )
        
        window2_mean, window2_std = window2
        self.window2_transform = mtf.ScaleIntensityRange(
            a_min=window2_mean - window2_std,
            a_max=window2_mean + window2_std,
            b_min=0, b_max=1, clip=True
        )
        
        window3_mean, window3_std = window3
        self.window3_transform = mtf.ScaleIntensityRange(
            a_min=window3_mean - window3_std,
            a_max=window3_mean + window3_std,
            b_min=0, b_max=1, clip=True
        )
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: shape [C, D, H, W] 或 [D, H, W]
            
        Returns:
            shape [C*3, D, H, W] 或 [3, D, H, W]，在通道维度拼接三个窗口
        """
        # 应用三个窗口归一化
        img_window1 = self.window1_transform(img)
        img_window2 = self.window2_transform(img)
        img_window3 = self.window3_transform(img)
        
        # 在通道维度拼接
        result = torch.cat([img_window1, img_window2, img_window3], dim=0)
        
        return result


class ThreeWindowOnWidth(mtf.Transform):
    def __init__(
        self,
        window1: tuple[float, float] = (40, 40),
        window2: tuple[float, float] = (500, 800),
        window3: tuple[float, float] = (40, 200),
    ) -> None:
        super().__init__()
        
        window1_mean, window1_std = window1
        self.window1_transform = mtf.ScaleIntensityRange(
            a_min=window1_mean - window1_std,
            a_max=window1_mean + window1_std,
            b_min=0, b_max=1, clip=True
        )
        
        window2_mean, window2_std = window2
        self.window2_transform = mtf.ScaleIntensityRange(
            a_min=window2_mean - window2_std,
            a_max=window2_mean + window2_std,
            b_min=0, b_max=1, clip=True
        )
        
        window3_mean, window3_std = window3
        self.window3_transform = mtf.ScaleIntensityRange(
            a_min=window3_mean - window3_std,
            a_max=window3_mean + window3_std,
            b_min=0, b_max=1, clip=True
        )
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: shape [C, D, H, W] 或 [D, H, W]
            
        Returns:
            shape [C, D, H, W*3] 或 [D, H, W*3]，在宽度维度拼接三个窗口
        """
        # 应用三个窗口归一化
        img_window1 = self.window1_transform(img)
        img_window2 = self.window2_transform(img)
        img_window3 = self.window3_transform(img)
        
        # 在宽度(W)维度拼接 (最后一个维度)
        result = torch.cat([img_window1, img_window2, img_window3], dim=-1)
        
        return result


class RandCropResize3D(mtf.Transform):
    """
    随机裁剪 0.75-1.0 的空间尺寸后再 resize 到指定大小。
    """
    def __init__(
        self,
        spatial_size: Sequence[int] | int,
        min_scale: float = 0.75,
        max_scale: float = 1.0,
        mode: str = InterpolateMode.AREA,
        align_corners: bool | None = None,
        dtype: DtypeLike | torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if min_scale <= 0 or max_scale <= 0 or min_scale > max_scale:
            raise ValueError(f"Invalid scale range: {min_scale} to {max_scale}")
        self.spatial_size = spatial_size
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.resize = mtf.Resize(
            spatial_size,
            mode=mode,
            align_corners=align_corners,
            dtype=dtype,
        )

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        # spatial dims are the last three axes, regardless of channel presence
        spatial_shape = img.shape[-3:]
        scale = float(torch.empty(1).uniform_(self.min_scale, self.max_scale).item())
        roi_size = [max(1, int(s * scale)) for s in spatial_shape]
        crop = mtf.RandSpatialCrop(roi_size=roi_size, random_center=True, random_size=False)
        img = crop(img)
        return self.resize(img)

