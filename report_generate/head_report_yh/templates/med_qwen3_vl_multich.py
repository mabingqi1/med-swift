import re
import torch
from pathlib import Path
from typing import List, Literal, Optional
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import monai.transforms as mtf

from swift.template import register_template
from swift.template.templates.qwen import Qwen3VLTemplate, QwenTemplateMeta
from swift.template.template_inputs import StdTemplateInputs
from swift.template.utils import Context

from report_generate.head_report_yh.utils.io import read_zst_or_nii
from report_generate.head_report_yh.utils.transform import ResizeOnly


AISU_WINDOW_XLSX = "/yinghepool/mabingqi/dataset/vlm/head_report/aisu_level/颅脑核心定义表v7-重要性排序版.xlsx"
DEFAULT_WINDOW = (85.0, 40.0)  # WW, WL
WINDOW_SLOTS = (
    (85.0, 40.0),    # brain window
    (400.0, 40.0),   # soft tissue window
    (1600.0, 500.0), # bone window
)
TARGET_DEPTH = 192


def _xlsx_col_idx(cell_ref: str) -> int:
    col = ""
    for ch in cell_ref:
        if ch.isalpha():
            col += ch.upper()
        else:
            break
    idx = 0
    for ch in col:
        idx = idx * 26 + ord(ch) - ord("A") + 1
    return idx - 1


def _read_xlsx_rows(xlsx_path: str) -> List[List[str]]:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows: List[List[str]] = []
    with ZipFile(xlsx_path) as zf:
        names = zf.namelist()
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("a:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))

        sheet_name = sorted(
            name for name in names
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        )[0]
        sheet = ET.fromstring(zf.read(sheet_name))

        def cell_text(cell: ET.Element) -> str:
            value = cell.find("a:v", ns)
            if value is None:
                inline = cell.find("a:is", ns)
                if inline is None:
                    return ""
                return "".join(t.text or "" for t in inline.findall(".//a:t", ns))
            text = value.text or ""
            if cell.attrib.get("t") == "s":
                return shared_strings[int(text)]
            return text

        for row in sheet.findall(".//a:sheetData/a:row", ns):
            values = {}
            for cell in row.findall("a:c", ns):
                values[_xlsx_col_idx(cell.attrib["r"])] = cell_text(cell).strip()
            if values:
                rows.append([values.get(idx, "") for idx in range(max(values) + 1)])
    return rows


def _extract_ww_wl(text: str) -> tuple[float, float] | None:
    match = re.search(r"WW\s*([+-]?\d+(?:\.\d+)?)\s*[，,、；;\s]*WL\s*([+-]?\d+(?:\.\d+)?)", text, re.I)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def _load_aisu_window_map(xlsx_path: str) -> dict[str, List[tuple[float, float]]]:
    window_map: dict[str, List[tuple[float, float]]] = {}
    if not Path(xlsx_path).exists():
        return window_map

    for row in _read_xlsx_rows(xlsx_path)[1:]:
        if len(row) < 5:
            continue
        aiu_aisu = row[0].strip()
        if not aiu_aisu:
            continue
        windows: List[tuple[float, float]] = []
        for text in row[3:5]:
            window = _extract_ww_wl(text)
            if window is not None and window not in windows:
                windows.append(window)
        if windows:
            window_map[aiu_aisu] = windows
    return window_map


AISU_WINDOW_MAP = _load_aisu_window_map(AISU_WINDOW_XLSX)


class MedQwen3VLTemplate(Qwen3VLTemplate):
    version = 'med-v3'
    norm_bbox = 'none'

    def _extract_row_data(self, inputs: StdTemplateInputs) -> dict:
        for attr in ("data", "raw_data", "extra", "metadata"):
            value = getattr(inputs, attr, None)
            if isinstance(value, dict):
                if isinstance(value.get("data"), dict):
                    return value["data"]
                return value
        return {}

    def _select_windows(self, inputs: StdTemplateInputs) -> List[Optional[tuple[float, float]]]:
        """返回每个槽位对应的窗宽/窗位，None 表示该槽位本次不需要（填零，不传梯度）。"""
        row = self._extract_row_data(inputs)
        structured_items = row.get("structure_aisu_v7") or row.get("structured_aisu") or []
        selected: List[tuple[float, float]] = []

        if isinstance(structured_items, list):
            for item in structured_items:
                if not isinstance(item, dict):
                    continue
                aiu_aisu = str(item.get("AIU_AISU", "")).strip()
                for window in AISU_WINDOW_MAP.get(aiu_aisu, []):
                    if window not in selected:
                        selected.append(window)

        if not selected:
            selected.append(DEFAULT_WINDOW)

        return [
            slot_window if slot_window in selected else None
            for slot_window in WINDOW_SLOTS
        ]

    def _apply_window(self, video: torch.Tensor, window: tuple[float, float]) -> torch.Tensor:
        window_width, window_level = window
        return mtf.ScaleIntensityRange(
            a_min=window_level - window_width / 2,
            a_max=window_level + window_width / 2,
            b_min=0,
            b_max=1,
            clip=True,
        )(video)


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
            spatial_size = (TARGET_DEPTH, 384, 384)
            pad_values = -2000
            fps = 2

            windows = self._select_windows(inputs)

            # transform：全部 D 帧给每个窗口共用
            base_transform = mtf.Compose([
                ResizeOnly((-1, 384, 384), mode='trilinear', align_corners=True, lazy=True),
                mtf.ResizeWithPadOrCrop(spatial_size, constant_values=pad_values, lazy=True),
            ])
            transform = base_transform

            # read
            video = read_zst_or_nii(inputs.videos[index])
            video = torch.from_numpy(video[None]).float()
            video = transform(video)
            if hasattr(video, "as_tensor"):
                video = video.as_tensor()  # [1, TARGET_DEPTH, H, W]

            # 多窗口叠为 C 通道（每帧同时观察三种窗口，类 RGB）
            # 未激活的槽位复用 brain window，保留完整解剖信息
            ch_tensors = []
            for window_choice in windows:
                w = window_choice if window_choice is not None else DEFAULT_WINDOW
                ch = self._apply_window(video, w)
                if hasattr(ch, "as_tensor"):
                    ch = ch.as_tensor()
                ch_tensors.append(ch[0])  # [TARGET_DEPTH, H, W]

            # [TARGET_DEPTH, 3, H, W] → 转为 [TARGET_DEPTH, C, H, W] 格式
            video = torch.stack(ch_tensors, dim=1) * 255  # [D, 3, H, W]
            video = video.contiguous()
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
