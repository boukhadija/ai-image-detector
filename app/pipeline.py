"""Image preprocessing for the app.

Every function here is a copy of the notebook pipeline (cells C4 and D2 of
notebooks/genimage_experiments_UNIFIED.ipynb). The app must see images exactly
the way the models saw them during training and testing, so do not change one
side without the other. tests/test_app.py checks that they stay identical.
"""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

CROP = 128          # crop size in pixels; images are never squeezed
N_CROPS = 5         # center + 4 corners
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

TO_TENSOR = T.ToTensor()
NORM_RESNET = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
NORM_CLIP = T.Normalize(CLIP_MEAN, CLIP_STD)


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=int(quality), subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def harmonize_format(image: Image.Image, file_format: str | None) -> Image.Image:
    """Give lossless uploads (PNG and friends) a JPEG-96 history.

    In GenImage every real photo is JPEG and every fake is PNG, so file format
    alone could reveal the answer (Grommelt et al., 2024). The notebook removes
    that clue by giving every PNG a JPEG history. The decision depends only on
    the file format, never on the label. The training data only had JPEG and
    PNG files; the app treats any other format (WebP, BMP, TIFF...) like PNG.
    """
    image = image.convert("RGB")
    return image if file_format == "JPEG" else jpeg_roundtrip(image, 96)


def crop_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of the 5 crops. Box 0 is the center crop."""
    xs = [(width - CROP) // 2, 0, width - CROP, 0, width - CROP]
    ys = [(height - CROP) // 2, 0, 0, height - CROP, height - CROP]
    return [(x, y, x + CROP, y + CROP) for x, y in zip(xs, ys)][:N_CROPS]


def enlarge_if_small(image: Image.Image) -> Image.Image:
    """Images under 128 px are enlarged (same rule as the notebook's crop128)."""
    width, height = image.size
    if min(width, height) >= CROP:
        return image
    scale = CROP / min(width, height)
    new_size = (max(CROP, math.ceil(width * scale)), max(CROP, math.ceil(height * scale)))
    return image.resize(new_size, Image.Resampling.BICUBIC)


def five_crops(image: Image.Image) -> list[Image.Image]:
    """Center + 4 corner crops of 128 px, each with a JPEG-96 roundtrip."""
    image = enlarge_if_small(image.convert("RGB"))
    return [jpeg_roundtrip(image.crop(box), 96) for box in crop_boxes(*image.size)]


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian. Low = blurry."""
    a = np.asarray(image.convert("L"), dtype=np.float32)
    laplacian = a[1:-1, 2:] + a[1:-1, :-2] + a[2:, 1:-1] + a[:-2, 1:-1] - 4 * a[1:-1, 1:-1]
    return float(laplacian.var())


def npr_tensor(image: Image.Image) -> torch.Tensor:
    """NPR-inspired residual, computed on the native 128 px crop BEFORE any resizing."""
    image = image.convert("RGB")
    a = np.asarray(image, dtype=np.float32) / 255.0
    small = image.resize((image.width // 2, image.height // 2), Image.Resampling.NEAREST)
    b = np.asarray(small.resize(image.size, Image.Resampling.NEAREST), dtype=np.float32) / 255.0
    residual = np.clip(0.5 + 0.5 * (a - b), 0, 1)
    tensor = torch.from_numpy(residual.transpose(2, 0, 1).copy()).unsqueeze(0)
    tensor = F.interpolate(tensor, size=(224, 224), mode="nearest").squeeze(0)
    return NORM_RESNET(tensor)


def clip_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return NORM_CLIP(TO_TENSOR(image))
