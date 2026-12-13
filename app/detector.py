"""The detector behind the app: CLIP ViT-L/14 (+ NPR ResNet-18), 128 px crops, honest "I don't know" answers.

Recipe (every setting is read from artifacts/rules.json; chosen on validation data in the notebook):
  1. Give PNG/lossless uploads a JPEG-96 history (removes the file-format shortcut).
  2. Cut 128 px crops ("crops": 5, 9, 17 or "tex9" = chosen by texture). Never squeeze the image.
  3. Score each crop with CLIP-L + linear probe and, if its weight is above 0, the NPR ResNet; calibrate; average.
  4. Mix: p = w * CLIP + (1 - w) * NPR, then temperature scaling so the shown % is calibrated.
  5. Rules: too small -> too blurry -> not confident ("can't tell") -> real / fake.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models

from app import pipeline

Image.MAX_IMAGE_PIXELS = 50_000_000   # refuse decompression bombs (about 7000 x 7000 px)

try:  # iPhone photos are HEIC. pillow-heif teaches Pillow to open them (pip install pillow-heif).
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

HEIC_BRANDS = (b"ftypheic", b"ftypheix", b"ftyphevc", b"ftypmif1", b"ftypmsf1")

REQUIRED_FILES = ("resnet_npr.pt", "clipL_probe.json", "calibrators.json", "rules.json")

MESSAGES = {
    "fake": "Likely AI-generated.",
    "real": "Likely a real photo.",
    "can't tell": "Can't tell: the models are not confident enough to decide.",
    "too blurry": ("Too blurry to judge. Blur erases the tiny traces AI generators leave, "
                   "and blurry images tend to look fake to our model."),
    "too small": f"Too small to judge. The shortest side needs at least {pipeline.CROP} px.",
}


class InvalidImageError(ValueError):
    """The upload is not an image we can read."""


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -40, 40)))


def temperature_scale(p, temperature: float) -> np.ndarray:
    """sigmoid(logit(p) / T). T < 1 makes scores more extreme. p = 0.5 stays 0.5, and the order of
    scores never changes, so every real/fake/can't-tell decision is the same as before scaling."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return sigmoid(np.log(p / (1 - p)) / temperature)


def calibrate(raw_scores, params: dict) -> np.ndarray:
    """Platt scaling, exactly as notebook cell C9."""
    return sigmoid(params["coef"] * np.asarray(raw_scores, dtype=float) + params["intercept"])


@dataclass
class Rules:
    clip_weight: float
    blur_cut: float
    confidence_band: float
    min_side: int
    version: str
    temperature: float = 1.0
    crops: int | str = 5          # 5, 9, 17, 'tex9' (notebook F4), 'spread9', 'whole', 'spread9+whole' (G)
    short_side: int = 0           # v5: shrink big images to this short side first (0 = off)
    sharpness_on: str = "center"  # v5: "whole" = blur check on the whole (rescaled) image

    @classmethod
    def from_json(cls, path: Path) -> "Rules":
        data = json.loads(Path(path).read_text())
        return cls(clip_weight=float(data["clip_weight"]), blur_cut=float(data["blur_cut"]),
                   confidence_band=float(data["confidence_band"]), min_side=int(data["min_side"]),
                   version=str(data.get("version", "unknown")),
                   temperature=float(data.get("temperature", 1.0)),
                   crops=parse_crops(data.get("crops", 5)),
                   short_side=int(data.get("short_side", 0)),
                   sharpness_on=str(data.get("sharpness_on", "center")))
    
def parse_crops(value) -> int | str:
    """rules.json "crops": 5, 9, 17, "tex9", "spread9", "whole" or "spread9+whole". Anything else is a mistake."""
    if value in ("tex9", "spread9", "whole", "spread9+whole"):
        return value
    if int(value) in (5, 9, 17):
        return int(value)
    raise ValueError(f'rules.json "crops" must be 5, 9, 17, "tex9", "spread9", "whole" or "spread9+whole", not {value!r}')
  
def decide(p_fake: float, sharp: float, min_side: int, rules: Rules) -> str:
    """Same order as notebook cell D6: later rules win."""
    decision = "fake" if p_fake >= 0.5 else "real"
    if abs(p_fake - 0.5) < rules.confidence_band:
        decision = "can't tell"
    if sharp < rules.blur_cut:
        decision = "too blurry"
    if min_side < rules.min_side:
        decision = "too small"
    return decision


def load_npr_resnet(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("class_to_idx") != {"fake": 0, "real": 1}:
        raise ValueError(f"{path} does not look like the notebook's NPR checkpoint")
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(checkpoint["model_state_dict"])
    return net.to(device).eval()


class Detector:
    def __init__(self, clip_model, clip_probe: dict, npr_net, calibrators: dict, rules: Rules,
                 device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.clip = clip_model.to(self.device).eval()
        self.coef = np.asarray(clip_probe["coef"], dtype=np.float32)
        self.intercept = float(clip_probe["intercept"])
        self.clip_platt = clip_probe["platt"]
        self.npr = npr_net.to(self.device).eval()
        self.npr_platt = calibrators["resnet_npr"]
        self.rules = rules

    @property
    def uses_npr(self) -> bool:
        """v4 uses CLIP only (weight 1.0): then the NPR model is skipped."""
        return self.rules.clip_weight < 1.0

    @property
    def model_version(self) -> str:
        return f"clipL14+npr_mix_{self.rules.version}" if self.uses_npr else f"clipL14_{self.rules.version}"

    @classmethod
    def from_artifacts(cls, folder: str | Path, device: str | None = None) -> "Detector":
        folder = Path(folder)
        missing = [name for name in REQUIRED_FILES if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing in {folder.resolve()}: {', '.join(missing)}. "
                                    "See docs/app.md, step 2.")
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        probe = json.loads((folder / "clipL_probe.json").read_text())
        import open_clip  # imported here so the tests do not need the 1.7 GB model
        # Load exactly as the notebook did ('ViT-L-14', 'openai'); a different config changes the features.
        clip_model, _, _ = open_clip.create_model_and_transforms(
            probe["architecture"], pretrained=probe["pretrained"], device=device)
        return cls(clip_model=clip_model, clip_probe=probe,
                   npr_net=load_npr_resnet(folder / "resnet_npr.pt", device),
                   calibrators=json.loads((folder / "calibrators.json").read_text()),
                   rules=Rules.from_json(folder / "rules.json"), device=device)

    @staticmethod
    def read_image(image_bytes: bytes) -> tuple[Image.Image, str | None]:
        """Decode an upload. Returns (RGB image as the person sees it, original file format)."""
        if not image_bytes:
            raise InvalidImageError("The file is empty.")
        is_heic = image_bytes[4:12] in HEIC_BRANDS
        if is_heic and not HEIC_SUPPORTED:
            raise InvalidImageError("HEIC photos (iPhone default) need the pillow-heif package "
                                    "(pip install pillow-heif). Or export the photo as JPEG and upload it again.")
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                file_format = image.format
                image.load()
                # Phone photos store their rotation in EXIF. Apply it, so the crop boxes match what the
                # person sees. Images without an EXIF rotation (all of GenImage) are unchanged.
                image = ImageOps.exif_transpose(image)
                if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
                    # 16-bit / float images: Pillow's convert("RGB") would clip them to white.
                    a = np.asarray(image, dtype=np.float32)
                    peak = 65535.0 if a.max() > 255 else 255.0
                    image = Image.fromarray(np.clip(a / peak * 255, 0, 255).astype(np.uint8))
                return image.convert("RGB"), file_format
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
            if is_heic:
                raise InvalidImageError("Could not read this HEIC photo. "
                                        "Export it as JPEG and upload it again.") from error
            raise InvalidImageError(f"Not a readable image ({error.__class__.__name__}).") from error

    @torch.inference_mode()
    def predict(self, image_bytes: bytes) -> dict:
        times = {}
        start = time.perf_counter()
        original, file_format = self.read_image(image_bytes)
        full, crops = pipeline.prepare(original, file_format, self.rules.short_side, self.rules.crops)
        min_side = min(original.size)
        sharp = pipeline.sharpness(full if self.rules.sharpness_on == "whole" else crops[0])
        times["preprocess_ms"] = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        x_clip = torch.stack([pipeline.clip_tensor(c) for c in crops]).to(self.device)
        features = F.normalize(self.clip.encode_image(x_clip).float(), dim=1).cpu().numpy()
        p_clip = calibrate(features @ self.coef + self.intercept, self.clip_platt)
        times["clip_ms"] = (time.perf_counter() - start) * 1000

        if self.uses_npr:
            start = time.perf_counter()
            x_npr = torch.stack([pipeline.npr_tensor(c) for c in crops]).to(self.device)
            logits = self.npr(x_npr).float().cpu().numpy()
            p_npr = calibrate(logits[:, 0] - logits[:, 1], self.npr_platt)   # model index 0 = FAKE
            times["npr_ms"] = (time.perf_counter() - start) * 1000
        else:
            p_npr = np.zeros_like(p_clip)          # weight 0, so it changes nothing

        w = self.rules.clip_weight
        p_mix = float(w * p_clip.mean() + (1 - w) * p_npr.mean())     # same number as notebook D6
        p_fake = float(temperature_scale(p_mix, self.rules.temperature))
        p_crops = temperature_scale(w * p_clip + (1 - w) * p_npr, self.rules.temperature)
        decision = decide(p_fake, sharp, min_side, self.rules)

        # Crop boxes in the coordinates of the uploaded image (small images were enlarged first,
        # big ones shrunk), so the page can draw them on the picture the person uploaded.
        enlarged = pipeline.enlarge_if_small(full)
        sx, sy = original.width / enlarged.width, original.height / enlarged.height
        boxes = [[round(l * sx), round(t * sy), round(r * sx), round(b * sy)]
                 for l, t, r, b in pipeline.select_boxes(enlarged, self.rules.crops)]
        
        return {
            "decision": decision,
            "message": MESSAGES[decision],
            "p_fake": round(p_fake, 4),
            "p_fake_raw": round(p_mix, 4),
            "scores": {"clip": round(float(p_clip.mean()), 4),
                       "npr": round(float(p_npr.mean()), 4) if self.uses_npr else None},
            "crops": [{"box": box, "p_fake": round(float(p), 4),
                       "kind": "whole" if pipeline.has_whole_view(self.rules.crops) and i == len(boxes) - 1 else "part"}
                      for i, (box, p) in enumerate(zip(boxes, p_crops))],
            "checks": {"min_side": min_side, "min_side_needed": self.rules.min_side,
                       "sharpness": round(sharp, 1), "blur_cut": self.rules.blur_cut,
                       "confidence_band": round(self.rules.confidence_band, 4)},
            "image": {"width": original.width, "height": original.height, "format": file_format},
            "model_version": self.model_version,
            "timing_ms": {k: round(v, 1) for k, v in times.items()},
        }
