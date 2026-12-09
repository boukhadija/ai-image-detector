# Design: AI image detector app

## Goal

Upload one image and get an honest answer: real, fake, or "I can't judge this image and here is why."
Every failure we measured in the experiments became a rule in the app, instead of a silent wrong answer.

## Requirements

| Requirement | How it is met |
|---|---|
| Same answers as the evaluated model | One shared pipeline (`app/pipeline.py`), tested pixel-for-pixel against the notebook (cells C4, D2) and end-to-end in cell E1 |
| No shortcut from file format or size | PNG gets a JPEG-96 history; 128 px crops, never squeezed |
| Honest when unsure | Rules: too small, too blurry, not confident |
| Explain the answer | Scores of both models, the 5 crop boxes with their scores, the checks that were applied |
| Safe with bad input | Empty, non-image, HEIC, >15 MB and decompression-bomb files are refused with a clear message |
| Phone photos | EXIF rotation applied, so boxes match what the person sees |
| Responsive server | Models run in a worker thread; every request gets an id in the logs |
| Honest about quality | `/api/info` serves the model card (test results + limits) and the page shows it |
| Measurable speed | Time per step returned with each answer and logged |

## Components

```
Browser (static/index.html)
   │  POST /api/predict (image file)
   ▼
FastAPI server (app/server.py)
   │  size limit, error handling, logging, loads models once at start-up
   ▼
Detector (app/detector.py)
   1. read image ─────────────── refuse if not an image
   2. pipeline (app/pipeline.py) PNG → JPEG-96 history; 5 crops of 128 px
   3. CLIP ViT-L/14 + linear probe ──┐
   4. NPR ResNet-18 ──────────────────┤ calibrated (Platt), averaged over crops
   5. mix: 0.6 × CLIP + 0.4 × NPR ◄───┘
   6. rules: too small → too blurry → can't tell → real / fake
   ▼
JSON: decision, message, p_fake, scores, crop boxes, checks, timing
```

Model files live in `artifacts/`. Their values come from notebook runs v2 (NPR, calibration) and
improve_v3 (CLIP probe, rules), and `rules.json` records which version is used.

## User experience

| Moment | What the person sees | Why |
|---|---|---|
| Waiting | Mascot (original gecko) idles next to the upload box | The page feels alive, the next step is obvious |
| Analysing | “解析中… Analyzing!” pulses over the image; verdict badge says “Thinking…” | A few seconds on a CPU: show that work is happening |
| Result | Gecko spin + “Ooh, we’re done!”, then the verdict badge, the P(fake) bar with the “can’t tell” zone, a pass/fail checklist, and the 5 crop boxes on the image | The answer comes with its reasons |
| Error | Clear message (empty file, not an image, HEIC, too large) | Never a crash or a Python traceback |

Accessibility: verdict text is announced to screen readers (`aria-live`), color is never the only signal
(every color has a word: OK / NO, Real / Fake), and all animations stop when the system asks for reduced motion.

## Trade-offs

| Choice | Why | Cost |
|---|---|---|
| 5 crops instead of 1 | +4 points on unseen generators (validation-chosen) | 5× compute |
| CLIP ViT-L/14 instead of B/32 | +4 to +12 points on unseen and damaged images | 1.7 GB download; a few seconds per image on CPU |
| "Can't tell" band | 95% accuracy on answered images | answers only about 65% of clean images from unseen generators |
| Blur cut 120 (v3.1) | catches 90% of blurred validation images | refuses about 10% of clean images |
| Models loaded once at start-up | fast requests | slow start (seconds) |
| No Grad-CAM in the app | per-crop scores explain *where* cheaply | less detailed than a heatmap |

## Failure cases (from the experiments)

| Input | What the app does | Evidence |
|---|---|---|
| Image smaller than 128 px | "too small" | 32 px images: 50% (chance) for every model |
| Blurry image | "too blurry" | blur: 50% for every model; blur makes everything look fake |
| Unseen generator, model unsure | "can't tell" | unseen clean: 87% overall, 95% when answering |
| Screenshot / heavy JPEG | answers, lower accuracy | unseen: 70% screenshot (simulated), 74% JPEG-75 |

## Testing

- `tests/test_app.py`: pipeline equals notebook; rule order; bad inputs; API status codes.
- Notebook cell E1: app vs notebook on 40 real test images with the real models.
- GitHub Actions runs all tests on every push (`.github/workflows/tests.yml`).

## Limits

- Tested on 8 GenImage generators, 400 test images each; newer generators may behave differently.
- "Screenshot" was simulated (half size + JPEG 85), not real phone screenshots.
- CPU speed depends on the laptop; a GPU makes it much faster.
