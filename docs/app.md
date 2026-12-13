# Running the web app

The app takes one image and answers **real**, **fake**, **can't tell**, **too blurry** or **too small**.
It uses the recipe chosen in notebook Section D: CLIP ViT-L/14 + NPR ResNet-18, 5 crops of 128 px, rules v3.1.

## 1. Install (once)

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 2. Get the model files (once)

The app needs these files in the `artifacts/` folder:

| File | Where it comes from |
|---|---|
| `rules.json`, `model_card.json` | already in the repo |
| `resnet_npr.pt` | Drive: `AI_Image_Detector/app_artifacts/` (made by notebook cell E1) |
| `calibrators.json` | same folder |
| `clipL_probe.json` | same folder |

Model files are not stored on GitHub (`.gitignore`), because they are large.
The CLIP ViT-L/14 weights (about 1.7 GB) download automatically the first time the app starts.

## 3. Start

```bash
uvicorn app.server:app --port 8000
```

Open <http://127.0.0.1:8000>, then upload an image.
On a laptop CPU, one image takes a few seconds (5 crops through CLIP ViT-L/14).

After a result appears, the local support helper can explain the score, crop/model agreement,
and the size, sharpness, and uncertainty rules. It is a rule-based helper—not a generative
LLM—and uses only the prediction summary sent to this same local server. It does not send the
image or question to an external AI provider and does not claim pixel-level explanations.

API for other programs:

```bash
curl -F "file=@photo.jpg" http://127.0.0.1:8000/api/predict
curl http://127.0.0.1:8000/health
```

Settings (optional): `AID_ARTIFACTS` (model folder), `AID_DEVICE` (`cpu`/`cuda`), `AID_MAX_UPLOAD_MB` (default 15).
iPhone HEIC photos are refused with a clear message: export them as JPEG first.

## 4. Test

```bash
python -m unittest tests.test_app -v
```

The tests use small stand-in models, so they run in seconds without the real model files.
The most important test, `SameAsNotebookTests`, reads cells C4 and D2 from the notebook and checks
that the app's crops and model inputs are pixel-identical to the notebook's own code.
Cell **E1** in the notebook runs the same check with the real models on 40 real test images.
