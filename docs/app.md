# Running the web app

The app takes one image and answers **real**, **fake**, **can't tell**, **too blurry** or **too small**.
It uses version v5, chosen in notebook Section G: a CLIP ViT-L/14 linear probe trained on GenImage + OpenFake, big images resized to 512 px on the short side, and the whole picture judged at once. All settings live in `artifacts/rules.json`.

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
| `clipL_probe.json` | Drive: `AI_Image_Detector/app_artifacts_v5/` (made by notebook cell G7) |
| `calibrators.json` | same folder |

v5 does not use the NPR model (`resnet_npr.pt`); it is only needed for older rules files (v3–v4).

Model files are not stored on GitHub (`.gitignore`), because they are large.
The CLIP ViT-L/14 weights (about 1.7 GB) download automatically the first time the app starts.

## 3. Start

```bash
uvicorn app.server:app --port 8000
```

Open <http://127.0.0.1:8000>, then upload an image.
On a laptop CPU, one image takes about a second (one CLIP ViT-L/14 pass).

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
iPhone photos work: HEIC files are read with `pillow-heif`, and iPhone JPEGs (MPO) are treated as JPEG.

## 4. Test

```bash
python -m unittest discover -s tests -v
```

The tests use small stand-in models, so they run in seconds without the real model files.
The most important test, `SameAsNotebookTests`, reads cells C4 and D2 from the notebook and checks
that the app's crops and model inputs are pixel-identical to the notebook's own code.
Cell **E1** in the notebook runs the same check with the real models on 40 real test images.
