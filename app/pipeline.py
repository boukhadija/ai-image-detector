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
    # MPO = the JPEG that iPhones save (a JPEG with an extra depth/preview picture inside): it IS a JPEG.
    return image if file_format in ("JPEG", "MPO") else jpeg_roundtrip(image, 96)

GRID_SIDE = {9: 3, 17: 4}   # 9 = 3x3 grid, 17 = 4x4 grid + the center (notebook cell F2)


def crop_boxes(width: int, height: int, n_crops: int = N_CROPS) -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of fixed-position crops. Box 0 is always the center crop.

    5 = center + 4 corners (notebook D2). 9 or 17 = an evenly spread grid, exactly like
    grid_crops() in notebook cell F2. The 9-crop grid contains the old 5 boxes.
    """
    center = ((width - CROP) // 2, (height - CROP) // 2)
    if n_crops == 5:
        xs = [center[0], 0, width - CROP, 0, width - CROP]
        ys = [center[1], 0, 0, height - CROP, height - CROP]
        return [(x, y, x + CROP, y + CROP) for x, y in zip(xs, ys)]
    if n_crops not in GRID_SIDE:
        raise ValueError(f"n_crops must be 5, 9, 17 or 'tex9', not {n_crops!r}")
    n = GRID_SIDE[n_crops]
    xs = np.linspace(0, width - CROP, n).round().astype(int)
    ys = np.linspace(0, height - CROP, n).round().astype(int)
    grid = [(int(x), int(y)) for y in ys for x in xs]
    if n % 2 == 1:                       # the middle grid box IS the center: use it once
        grid.pop((n * n) // 2)
    return [(x, y, x + CROP, y + CROP) for x, y in [center] + grid]


def texture_boxes(image: Image.Image, k: int = 9, n_poor: int = 2) -> list[tuple[int, int, int, int]]:
    """Crops chosen by texture (TextureCrop / AIDE idea), exactly like texture_crops() in notebook F2.

    Scan the WHOLE image in 128 px tiles every 64 px and measure detail (variance of the Laplacian).
    Keep the center crop first (the blur check uses it), then the k-1-n_poor most detailed tiles,
    where generators leave the most traces, and the n_poor flattest tiles.
    """
    width, height = image.size
    center = ((width - CROP) // 2, (height - CROP) // 2)
    xs = sorted(set(list(range(0, width - CROP + 1, CROP // 2)) + [width - CROP]))
    ys = sorted(set(list(range(0, height - CROP + 1, CROP // 2)) + [height - CROP]))
    gray = image.convert("L")
    tiles = [(sharpness(gray.crop((x, y, x + CROP, y + CROP))), (x, y)) for y in ys for x in xs]
    tiles = [t for t in tiles if t[1] != center]
    tiles.sort(key=lambda t: t[0], reverse=True)
    chosen = [t[1] for t in tiles[:k - 1 - n_poor]] + [t[1] for t in tiles[::-1][:n_poor]]
    chosen = list(dict.fromkeys(chosen))                  # no duplicates
    while len(chosen) < k - 1:                            # tiny images have few tiles
        chosen.append(center)
    return [(x, y, x + CROP, y + CROP) for x, y in [center] + chosen]


SHORT_SIDE = 512    # v5: big images are shrunk to this short side first (the scale of the training images)


def rescale(image: Image.Image, short_side: int | None = SHORT_SIDE) -> Image.Image:
    """Shrink (never enlarge) so the SHORT side is short_side px. The shape is kept: no squeezing.

    The model learned from images about 512 px wide. A 4032 px phone photo seen at full size
    puts each 128 px box on a tiny, smooth spot, which looks "fake" and "blurry" to the model.
    0 or None = off (rules v4 and older).
    """
    width, height = image.size
    short = min(width, height)
    if not short_side or short <= short_side:
        return image
    scale = short_side / short
    return image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                        Image.Resampling.LANCZOS)


def _tile_positions(start: int, end: int, size: int, step: int = 32) -> list[int]:
    """Left (or top) edges of 128 px tiles whose CENTER lies in [start, end), every 32 px,
    always kept inside the image."""
    centers = list(range(start + step // 2, end, step)) or [(start + end) // 2]
    return sorted({min(max(c - CROP // 2, 0), size - CROP) for c in centers})


def spread_boxes(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """'spread9': split the image into a 3 x 3 grid of areas and take the MOST DETAILED 128 px
    tile inside EACH area. The 9 boxes cover the whole picture (no clusters, no blank corners)
    and still land on detail, where generators leave traces. Box 0 comes from the middle area."""
    width, height = image.size
    gray = image.convert("L")
    x_edges = np.linspace(0, width, 4).round().astype(int)
    y_edges = np.linspace(0, height, 4).round().astype(int)
    areas = [(1, 1)] + [(r, c) for r in range(3) for c in range(3) if (r, c) != (1, 1)]
    boxes = []
    for r, c in areas:
        xs = _tile_positions(x_edges[c], x_edges[c + 1], width)
        ys = _tile_positions(y_edges[r], y_edges[r + 1], height)
        best = max(((sharpness(gray.crop((x, y, x + CROP, y + CROP))), (x, y)) for y in ys for x in xs),
                   key=lambda t: t[0])[1]
        boxes.append((best[0], best[1], best[0] + CROP, best[1] + CROP))
    return boxes


CROP_MODES = (5, 9, 17, "tex9", "spread9", "whole", "spread9+whole")


def whole_box(image: Image.Image) -> tuple[int, int, int, int]:
    """'whole': the central square of the picture (side = short side), shown to CLIP at 224 px.
    This is how CLIP normally sees an image (resize + center crop, as in UnivFD, Ojha et al. 2023):
    it sees the whole scene and its meaning, but loses the tiny pixel traces."""
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return (left, top, left + side, top + side)


def select_boxes(image: Image.Image, n_crops=N_CROPS) -> list[tuple[int, int, int, int]]:
    """Boxes for an image that is already enlarged if small. n_crops: 5, 9, 17, 'tex9', 'spread9',
    'whole' or 'spread9+whole'. A 'whole' box is always the LAST box."""
    if n_crops == "whole":
        return [whole_box(image)]
    if n_crops == "spread9+whole":
        return spread_boxes(image) + [whole_box(image)]
    if n_crops == "spread9":
        return spread_boxes(image)
    if n_crops == "tex9":
        return texture_boxes(image, 9)
    return crop_boxes(*image.size, n_crops)



def enlarge_if_small(image: Image.Image) -> Image.Image:
    """Images under 128 px are enlarged (same rule as the notebook's crop128)."""
    width, height = image.size
    if min(width, height) >= CROP:
        return image
    scale = CROP / min(width, height)
    new_size = (max(CROP, math.ceil(width * scale)), max(CROP, math.ceil(height * scale)))
    return image.resize(new_size, Image.Resampling.BICUBIC)


def has_whole_view(n_crops) -> bool:
    return str(n_crops).endswith("whole")


def crops(image: Image.Image, n_crops=N_CROPS) -> list[Image.Image]:
    """What the model looks at: 128 px crops, each with a JPEG-96 roundtrip and no resizing,
    and for 'whole' modes, the whole-picture view (last) shrunk to 224 px."""
    image = enlarge_if_small(image.convert("RGB"))
    boxes = select_boxes(image, n_crops)
    n_parts = len(boxes) - int(has_whole_view(n_crops))
    views = [jpeg_roundtrip(image.crop(box), 96) for box in boxes[:n_parts]]
    if has_whole_view(n_crops):
        views.append(image.crop(boxes[-1]).resize((224, 224), Image.Resampling.BICUBIC))
    return views


def prepare(image: Image.Image, file_format: str | None, short_side: int | None, n_crops):
    """v5: the WHOLE path from a decoded upload to what the model sees. The app AND the notebook
    (Section G) call this same function, so they can never differ.
    Returns (full image after format fix and rescale, list of 128 px crops)."""
    full = rescale(harmonize_format(image, file_format), short_side)
    return full, crops(full, n_crops)


def five_crops(image: Image.Image) -> list[Image.Image]:
    """Center + 4 corner crops (the notebook's five_crops, used by the parity test)."""
    return crops(image, 5)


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
