# AI Image Detector

An image-forensics research project for estimating whether an image is real or AI-generated. The repository contains a web-based detector, image-classification training and evaluation workflows, FFT/DCT feature experiments, robustness tests, and calibration tools.

> **Important:** This is a research prototype. A detector score is an estimate, not proof of an image's origin. Performance can vary with image source, compression, generators, and other conditions.

## Project overview

The primary website is a local **FastAPI** app. It analyzes an uploaded image, displays its verdict and model checks, and provides a local rule-based support helper to explain the reported score and checks. The helper is not a generative AI model and does not send images or questions to an external AI service.

The current web detector uses the **v5 CLIP ViT-L/14 linear-probe model**. It resizes large images while preserving their aspect ratio, evaluates a whole-scene view, and applies minimum-size, sharpness, and uncertainty rules. Its settings and evaluation summary are in [`artifacts/rules.json`](artifacts/rules.json) and [`artifacts/model_card.json`](artifacts/model_card.json). Model weights and probe artifacts are not included in Git and must be obtained separately; see the [web app setup guide](docs/app.md).

Separate CIFAKE experiments in this repository train a baseline CNN, ResNet-18, and an FFT/DCT logistic-regression classifier. Their workflows support comparison and robustness evaluation; they are distinct from the v5 model used by the primary website.

## Main research (GenImage notebook)

All experiments are in `notebooks/genimage_experiments_UNIFIED.ipynb` (run in order on a Colab GPU).

| Section | What it does |
|---|---|
| A–B | BigGAN experiments that revealed a size shortcut; GenImage sampling and splits |
| C | Removes the JPEG/PNG and size shortcut; 3 detectors, 144 tests |
| D | v3: bigger CLIP, 5 crops, CLIP+NPR mix, "can't tell" rules; final test once (D7) |
| E | Exports the models; checks that the app matches the notebook |
| F | v4: training with video-like damage, texture crops; final test once (F8) |
| G | v5: GenImage + OpenFake, whole-picture view, rules from validation; final test once (G6) |

**Final results** (balanced accuracy %, each test run once; source `results/section_G/G6_final_test.csv`):

| Test | v3.2 | v4 | v5 |
|---|---|---|---|
| GenImage unseen generators, clean | 86.6 | 84.8 | 82.2 |
| GenImage unseen, video frame (simulated) | 56.2 | 61.6 | 79.4 |
| OpenFake, 19 held-out modern generators | – | 83.0 | 81.8 |
| Reddit images, as posted | – | 69.1 | 85.8 |

**Limitations:** v5 misses AI edits of real photos, real video frames are still hard, and the modern test sets are small (240 Reddit images, 39 real).

**Team:** Khadija Boudalaa (GenImage notebook, shortcut fix, v3–v5, web app and tests); Ismail Hageb (baseline CNN, frequency model, robustness, calibration, support helper).


## Navigate the repository

| Path | Purpose |
|---|---|
| [`app/`](app/) | FastAPI detector, image preprocessing, website assets, and local support helper |
| [`models/detector.py`](models/detector.py) | Baseline CNN and ResNet-18 architectures for the CIFAKE experiments |
| [`src/dataset.py`](src/dataset.py) | Prepare train, validation, and test splits |
| [`src/frequency_features.py`](src/frequency_features.py) | FFT radial-spectrum and low-frequency DCT feature extraction |
| [`src/calibration.py`](src/calibration.py) | Expected calibration error, temperature scaling, and reliability diagrams |
| [`src/robustness.py`](src/robustness.py) | JPEG, resize, blur, and synthetic screenshot transformations |
| [`train.py`](train.py), [`evaluate.py`](evaluate.py), [`predict.py`](predict.py) | CNN training, evaluation, and single-image prediction |
| [`train_frequency.py`](train_frequency.py), [`evaluate_frequency.py`](evaluate_frequency.py) | FFT/DCT classifier training and evaluation |
| [`evaluate_robustness.py`](evaluate_robustness.py) | Labeled test-set corruption benchmark; writes results to CSV |
| [`visualize_frequency.py`](visualize_frequency.py) | Create an image, FFT, and DCT visualization |
| [`tests/`](tests/) | Unit and regression tests |
| [`docs/app.md`](docs/app.md), [`docs/design.md`](docs/design.md) | Detailed app setup and design notes |
| [`notebooks/`](notebooks/) | Experiment notebooks and model-development workflows |

## Run the web app

Use Python 3.12 or another Python version supported by the pinned packages. From the repository root:

```bash
python3.12 -m venv .venv-app
source .venv-app/bin/activate          # Windows: .venv-app\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Get the v5 `clipL_probe.json` and `calibrators.json` files from the project team's `AI_Image_Detector/app_artifacts_v5/` folder and put them in `artifacts/`. The large CLIP backbone weights download the first time the app starts. Then run:

```bash
python -m uvicorn app.server:app --port 8000
```

Open <http://127.0.0.1:8000>. The app requires the model artifacts and is not launched by `streamlit run app.py`; see the [complete setup guide](docs/app.md) for requirements, troubleshooting, and testing.

## Reproduce the CIFAKE experiments

### Prepare data

Download and extract CIFAKE so its source directory contains `train/REAL`, `train/FAKE`, `test/REAL`, and `test/FAKE`. Prepare project splits with:

```bash
python src/dataset.py --source-dir /path/to/CIFAKE --output-dir data --val-fraction 0.1 --seed 42
```

This creates `data/{train,val,test}/{fake,real}`. The official test split remains held out; use validation data for model selection and calibration.

### Train and evaluate classifiers

Example commands for the CIFAKE CNN models:

```bash
python train.py --model baseline --checkpoint checkpoints/tuned_baseline.pt
python train.py --model resnet18 --checkpoint checkpoints/resnet18_finetuned.pt
python evaluate.py --checkpoint checkpoints/resnet18_finetuned.pt --device auto
python predict.py path/to/image.jpg --checkpoint checkpoints/resnet18_finetuned.pt --device auto
```

Train and evaluate the FFT/DCT feature classifier:

```bash
python train_frequency.py
python evaluate_frequency.py --checkpoint checkpoints/frequency_features.joblib
python visualize_frequency.py data/test/fake/your_image.jpg --show
```

The frequency classifier combines per-channel radial FFT magnitudes with low-frequency DCT coefficients. Training and evaluation options—including image size, FFT bins, and DCT size—are available through each script's `--help`.

### Robustness and calibration

Evaluate the ResNet-18 checkpoint under JPEG compression, resizing, blur, and synthetic screenshot-style transformations:

```bash
python evaluate_robustness.py --model resnet18 --checkpoint checkpoints/resnet18_finetuned.pt --output reports/resnet18_robustness.csv --device auto
```

For the frequency model, pass its checkpoint instead:

```bash
python evaluate_robustness.py --checkpoint checkpoints/frequency_features.joblib --data-dir data --output reports/frequency_robustness.csv
```

`evaluate.py` fits temperature scaling on validation logits and reports test-set expected calibration error (ECE) with a reliability diagram. The robustness benchmark uses labeled test images and reports accuracy changes; single-image transformation checks in the website are not accuracy measurements.

## Tests

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover data and model utilities, calibration, robustness transformations, web API behavior, and app preprocessing. Tests use lightweight stand-in models where practical; running the real web detector additionally requires its separately distributed artifacts.

## Data, artifacts, and reports

Dataset files, trained checkpoints, and large model artifacts are excluded from Git. Keep them in their expected local folders (`data/`, `checkpoints/`, and `artifacts/`) and follow the project's shared storage instructions. Evaluation outputs such as reliability diagrams and robustness CSVs are generated by the commands above.
