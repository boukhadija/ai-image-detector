"""Tests for the web app.

1. The app processes images EXACTLY like the notebook (cells C4 and D2 are read
   straight from notebooks/genimage_experiments_UNIFIED.ipynb and compared).
2. The "too small / too blurry / can't tell" rules work.
3. The API handles good and bad uploads.
The real models are replaced by small stand-ins, so these tests run in seconds.
"""

from __future__ import annotations

import io
import json
import math
import random
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T

from app import pipeline
from app.detector import Detector, InvalidImageError, Rules, decide, parse_crops, temperature_scale

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "genimage_experiments_UNIFIED.ipynb"
RULES = Rules.from_json(ROOT / "artifacts" / "rules.json")


def make_image(size, file_format, seed=0, blur=0.0) -> tuple[bytes, Image.Image]:
    rng = np.random.default_rng(seed)
    array = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    image = Image.fromarray(array)
    if blur:
        image = image.filter(ImageFilter.GaussianBlur(blur))
    buffer = io.BytesIO()
    image.save(buffer, format=file_format)
    return buffer.getvalue(), image


class StubClip(nn.Module):
    """Stands in for CLIP ViT-L/14: same input (3x224x224) and output size (768)."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(3 * 8 * 8, 768)

    def encode_image(self, x):
        return self.proj(F.adaptive_avg_pool2d(x.float(), 8).flatten(1))


def stub_detector() -> Detector:
    torch.manual_seed(0)
    npr = models.resnet18(weights=None)
    npr.fc = nn.Linear(npr.fc.in_features, 2)
    probe = {"coef": np.random.default_rng(0).normal(size=768).tolist(), "intercept": 0.0,
             "platt": {"coef": 1.0, "intercept": 0.0}}
    calibrators = {"resnet_npr": {"coef": 1.0, "intercept": 0.0}}
    return Detector(StubClip(), probe, npr, calibrators, RULES, device="cpu")


def notebook_functions() -> dict:
    """Run the notebook's own C4 and D2 code so the app can be compared against it."""
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    c4 = next(s for s in cells if "def harmonize_format" in s and "def npr_tensor" in s)
    d2 = next(s for s in cells if "def five_crops" in s and "def damaged_full" in s)
    c4 = c4.split("print('Transform smoke test:')")[0]          # skip the smoke test at the end of C4
    namespace = dict(io=io, math=math, random=random, np=np, torch=torch, F=F, Image=Image,
                     ImageOps=ImageOps, ImageFilter=ImageFilter, T=T, Dataset=Dataset, DataLoader=DataLoader,
                     CROP=128, CONDITIONS=[], BATCH_SIZE=4, NUM_WORKERS=0, AMP=False, N_CROPS=5,
                     row_file=lambda row: row)
    exec(c4, namespace)
    exec(d2, namespace)
    return namespace


@unittest.skipUnless(NOTEBOOK.is_file(), "notebook not found")
class SameAsNotebookTests(unittest.TestCase):
    """If one of these fails, the app no longer matches what was tested in the notebook."""

    @classmethod
    def setUpClass(cls):
        cls.nb = notebook_functions()

    def test_crops_and_model_inputs_are_identical(self):
        for size in [(70, 120), (128, 128), (500, 375), (1024, 768)]:
            for file_format in ("PNG", "JPEG"):
                data, _ = make_image(size, file_format, seed=sum(size))
                with Image.open(io.BytesIO(data)) as im:
                    notebook_full = self.nb["damaged_full"](im, "crop128_jpeg96")
                    notebook_crops = self.nb["five_crops"](notebook_full)
                    notebook_center = self.nb["condition_image"](im, "crop128_jpeg96")
                image, fmt = Detector.read_image(data)
                app_full = pipeline.harmonize_format(image, fmt)
                app_crops = pipeline.five_crops(app_full)
                self.assertEqual(len(app_crops), 5)
                np.testing.assert_array_equal(np.asarray(app_crops[0]), np.asarray(notebook_center))
                for a, b in zip(app_crops, notebook_crops):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                    self.assertTrue(torch.equal(pipeline.npr_tensor(a), self.nb["image_tensor"](b, "npr")))
                    self.assertTrue(torch.equal(pipeline.clip_tensor(a), self.nb["image_tensor"](b, "clip")))
                self.assertEqual(pipeline.sharpness(app_crops[0]), self.nb["sharpness"](notebook_crops[0]))


class RuleTests(unittest.TestCase):
    def test_order_of_rules(self):
        sure = RULES.confidence_band + (0.5 - RULES.confidence_band) / 2    # safely outside the "can't tell" zone
        self.assertEqual(decide(0.5 + sure, 500, 512, RULES), "fake")
        self.assertEqual(decide(0.5 - sure, 500, 512, RULES), "real")
        self.assertEqual(decide(0.52, 500, 512, RULES), "can't tell")
        self.assertEqual(decide(0.5 + sure, 10, 512, RULES), "too blurry")
        self.assertEqual(decide(0.5 + sure, 10, 64, RULES), "too small")     # too small wins over everything

    def test_rules_file_values(self):
        """Works for v3.2 and v4: the values must be sensible, whatever version is installed."""
        self.assertEqual(RULES.blur_cut, 120.0)
        self.assertEqual(RULES.min_side, 128)
        self.assertTrue(0.0 <= RULES.clip_weight <= 1.0)
        self.assertTrue(0.0 < RULES.confidence_band < 0.5)
        self.assertTrue(RULES.temperature > 0)
        self.assertIn(RULES.crops, (5, 9, 17, "tex9"))

    def test_temperature_scaling_never_changes_a_decision(self):
        """v3.2 must give exactly the v3.1 decision for every raw score."""

        raw_band = json.loads((ROOT / "artifacts" / "rules.json").read_text())["confidence_band_raw"]
        old_rules = Rules(clip_weight=0.6, blur_cut=120.0, confidence_band=raw_band, min_side=128, version="v3.1")
        for p_raw in np.linspace(0.001, 0.999, 999):
            p_new = float(temperature_scale(p_raw, RULES.temperature))
            self.assertEqual(decide(p_raw, 500, 512, old_rules), decide(p_new, 500, 512, RULES), msg=f"p={p_raw}")
        self.assertAlmostEqual(float(temperature_scale(0.5, RULES.temperature)), 0.5)
    def test_grid_crops(self):
        """9 and 17 crops: right count, all 128 px, inside the image, center first, 9 keeps the old 5."""
        for size in [(640, 480), (500, 375), (128, 128), (1071, 800)]:
            old = pipeline.crop_boxes(*size, 5)
            for n in (9, 17):
                boxes = pipeline.crop_boxes(*size, n)
                self.assertEqual(len(boxes), n)
                self.assertEqual(boxes[0], old[0])
                for l, t, r, b in boxes:
                    self.assertEqual((r - l, b - t), (pipeline.CROP, pipeline.CROP))
                    self.assertTrue(0 <= l and r <= size[0] and 0 <= t and b <= size[1])
            self.assertTrue(set(old) <= set(pipeline.crop_boxes(*size, 9)))
        with self.assertRaises(ValueError):
            pipeline.crop_boxes(640, 480, 7)

    def test_texture_crops_pick_the_detailed_part(self):
        """'tex9': 9 crops, center first, and the most detailed tiles come from the textured half."""
        rng = np.random.default_rng(0)
        pixels = np.full((480, 640, 3), 120, dtype=np.uint8)
        pixels[:, 320:] = rng.integers(0, 256, (480, 320, 3), dtype=np.uint8)   # right half = texture
        image = Image.fromarray(pixels)
        boxes = pipeline.select_boxes(image, "tex9")
        self.assertEqual(len(boxes), 9)
        self.assertEqual(boxes[0], pipeline.crop_boxes(640, 480, 5)[0])
        self.assertTrue(all(l >= 320 for l, t, r, b in boxes[1:7]))            # 6 richest tiles
        self.assertTrue(all(r <= 320 for l, t, r, b in boxes[7:]))              # 2 flattest tiles
        self.assertEqual(len(pipeline.crops(Image.new("RGB", (128, 128)), "tex9")), 9)
        with self.assertRaises(ValueError):
            parse_crops(7)  

class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = stub_detector()

    def test_output_has_everything_the_page_needs(self):
        data, _ = make_image((500, 375), "PNG")
        result = self.detector.predict(data)
        for key in ("decision", "message", "p_fake", "scores", "crops", "checks", "image", "model_version", "timing_ms"):
            self.assertIn(key, result)
        self.assertEqual(len(result["crops"]), 9 if RULES.crops == "tex9" else RULES.crops)
        self.assertTrue(0.0 <= result["p_fake"] <= 1.0)
        self.assertEqual(result["crops"][0]["box"], [186, 123, 314, 251])   # center crop of 500x375

    def test_small_image_is_refused(self):
        data, _ = make_image((100, 80), "JPEG")
        result = self.detector.predict(data)
        self.assertEqual(result["decision"], "too small")
        self.assertLessEqual(max(b for c in result["crops"] for b in c["box"]), 100)   # boxes inside the image

    def test_blurry_image_is_flagged(self):
        data, _ = make_image((400, 400), "PNG", blur=3)
        self.assertEqual(self.detector.predict(data)["decision"], "too blurry")

    def test_bad_files(self):
        for bad in (b"", b"not an image at all", b"%PDF-1.4 fake pdf"):
            with self.assertRaises(InvalidImageError):
                self.detector.predict(bad)

    def test_phone_rotation_is_applied(self):
        buffer = io.BytesIO()
        exif = Image.Exif(); exif[0x0112] = 6            # EXIF "rotate 90": how phones store portrait photos
        Image.new("RGB", (400, 300)).save(buffer, format="JPEG", exif=exif.tobytes())
        result = self.detector.predict(buffer.getvalue())
        self.assertEqual((result["image"]["width"], result["image"]["height"]), (300, 400))

    def test_heic_gets_a_clear_message(self):
        with self.assertRaisesRegex(InvalidImageError, "HEIC"):
            self.detector.predict(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 100)
    def test_real_heic_photo_is_read(self):
        """iPhone photos (HEIC) are read like any other photo when pillow-heif is installed."""
        from app import detector as detector_module
        if not detector_module.HEIC_SUPPORTED:
            self.skipTest("pillow-heif not installed")
        buffer = io.BytesIO()
        Image.new("RGB", (400, 300), (10, 200, 30)).save(buffer, format="HEIF")
        image, file_format = Detector.read_image(buffer.getvalue())
        self.assertEqual((image.size, file_format), ((400, 300), "HEIF"))
        self.assertIn(self.detector.predict(buffer.getvalue())["decision"],
                      {"real", "fake", "can't tell", "too blurry"})

        

    def test_v4_settings_clip_only_and_texture_crops(self):
        """v4 rules: tex9 crops and CLIP only (weight 1.0). The NPR model is skipped and the page hides it."""
        import dataclasses
        detector = stub_detector()
        detector.rules = dataclasses.replace(RULES, crops="tex9", clip_weight=1.0)
        result = detector.predict(make_image((640, 480), "JPEG")[0])
        self.assertEqual(len(result["crops"]), 9)
        self.assertIsNone(result["scores"]["npr"])
        self.assertNotIn("npr_ms", result["timing_ms"])
        self.assertAlmostEqual(result["p_fake_raw"], result["scores"]["clip"], places=3)

    def test_16_bit_images_are_not_turned_white(self):
        pixels = (np.random.default_rng(0).random((300, 400)) * 65535).astype(np.uint16)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        image, _ = Detector.read_image(buffer.getvalue())
        self.assertLess(np.asarray(image).mean(), 200)          # was 254.5 (all white) before the fix

    def test_grayscale_and_transparency_are_accepted(self):
        for mode in ("L", "RGBA"):
            buffer = io.BytesIO()
            Image.new(mode, (300, 300)).save(buffer, format="PNG")
            self.assertIn(self.detector.predict(buffer.getvalue())["decision"],
                          {"real", "fake", "can't tell", "too blurry"})


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.server import app
        app.state.detector = stub_detector()       # skip loading the real 1.7 GB model
        cls.client = TestClient(app)

    def test_health_and_page(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        self.assertIn("AI Image Detector", self.client.get("/").text)

    def test_predict_ok(self):
        data, _ = make_image((300, 300), "JPEG")
        response = self.client.post("/api/predict", files={"file": ("x.jpg", data, "image/jpeg")})
        self.assertEqual(response.status_code, 200)
        self.assertIn("total_ms", response.json()["timing_ms"])
        self.assertIn("request_id", response.json())

    def test_info_has_model_card_and_rules(self):
        info = self.client.get("/api/info").json()
        self.assertEqual(info["rules"]["blur_cut"], 120.0)
        self.assertEqual(len(info["model_card"]["results_unseen"]), 5)

    def test_predict_rejects_non_images(self):
        response = self.client.post("/api/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
        self.assertEqual(response.status_code, 400)

    def test_predict_rejects_huge_files(self):
        response = self.client.post("/api/predict", files={"file": ("big.jpg", b"0" * (15 * 1024 * 1024 + 10), "image/jpeg")})
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
