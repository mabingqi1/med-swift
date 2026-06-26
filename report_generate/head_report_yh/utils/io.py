import os
os.environ["ITK_NIFTI_SFORM_PERMISSIVE"] = "1"

import copy
import json

import numpy as np
import SimpleITK as sitk
import zstandard as zstd


def read_zst(path_image: str):
    with open(path_image, 'rb') as f:
        shape_str = f.readline().decode('utf-8').strip()
        dtype_str = f.readline().decode('utf-8').strip()
        compressed_data = f.read()
    dctx = zstd.ZstdDecompressor()
    decompressed_data = dctx.decompress(compressed_data)
    shape = eval(shape_str)
    img = np.frombuffer(decompressed_data, dtype=dtype_str).reshape(shape)
    return img


def read_nii(path_image: str):
    image_itk = sitk.ReadImage(path_image)
    image = sitk.GetArrayFromImage(image_itk)
    return image


def read_nii_with_spaicng(path_image: str):
    image_itk = sitk.ReadImage(path_image)
    image = sitk.GetArrayFromImage(image_itk)
    spacing = list(image_itk.GetSpacing())
    return image, spacing


def _normalize_image_path(path_image):
    if isinstance(path_image, (list, tuple)):
        if len(path_image) != 1:
            raise NotImplementedError(f"Expected one image path, got {len(path_image)} paths: {path_image!r}")
        path_image = path_image[0]
    if isinstance(path_image, os.PathLike):
        path_image = os.fspath(path_image)
    if isinstance(path_image, str):
        path_image = path_image.strip()
    return path_image


def read_zst_or_nii(path_image: str):
    path_image = _normalize_image_path(path_image)
    if isinstance(path_image, str) and path_image.endswith(".zst"):
        image = read_zst(path_image).transpose(2,1,0).copy()
    elif isinstance(path_image, str) and path_image.endswith(".nii.gz"):
        image = read_nii(path_image)
    else:
        raise NotImplementedError(f"Unsupported image path type or suffix: {type(path_image).__name__} {path_image!r}")
    return image



def read_zst_or_nii_with_spacing_xyz(path_image: str, default_spacing=(1.,1.,1.)):
    path_image = _normalize_image_path(path_image)
    spacing = copy.deepcopy(default_spacing)
    if isinstance(path_image, str) and path_image.endswith(".zst"):
        image = read_zst(path_image).transpose(2,1,0).copy()
        spacing = (1., 1., 1.)
    elif isinstance(path_image, str) and path_image.endswith(".nii.gz"):
        image, spacing = read_nii_with_spaicng(path_image)
    else:
        raise NotImplementedError(f"Unsupported image path type or suffix: {type(path_image).__name__} {path_image!r}")
    return image, spacing


def read_jsonl(path_jsonl: str):
    with open(path_jsonl) as f:
        datas = []
        for line in f:
            datas.append(json.loads(line))
    return datas


def write_jsonl(datas, path_jsonl: str):
    with open(path_jsonl, 'w') as f:
        f.write("\n".join([json.dumps(x, ensure_ascii=False) for x in datas]))
