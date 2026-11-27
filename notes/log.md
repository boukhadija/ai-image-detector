cat > notes/log.md <<'EOF'
# AI Image Forensics — Research Log

## November 17, 2026

### Experiment 1: Shared Preprocessing

Objective:
Centralize image preprocessing without changing ResNet18 predictions.

Completed:
- Created src/preprocessing.py.
- Updated gradcam.py.
- Updated gradcam_batch_review.py.
- Verified both scripts produce identical tensors.
- Verified original and updated model outputs match.

Results:
- Image size: 224 x 224
- Maximum tensor difference: 0.0
- Maximum prediction difference: 0.0
- Predicted class: FAKE

Conclusion:
The preprocessing refactor preserved model behavior on the tested CIFAKE image.

### Experiment 2: Grad-CAM Sanity Check

Status: Not started.

Research question:
Do Grad-CAM explanations change when model parameters are progressively randomized?

Planned work:
- Fix the target class across comparisons.
- Randomize model layers progressively.
- Measure heatmap similarity.
- Generate a CSV and comparison chart.
EOF
## November 18, 2026 — Grad-CAM Parameter Randomization

### Objective
Evaluate whether Grad-CAM explanations are sensitive to changes in trained model parameters.

### Method
- Model: Fine-tuned ResNet18 trained on CIFAKE.
- Sample: 80 test images (20 TP, 20 TN, 20 FP, 20 FN).
- Random seed: 42.
- Target class: Fixed to the trained model's predicted class.
- Randomization: Cumulative, beginning with layer4, then layer3, layer2, and layer1.
- Comparisons: 320 image-stage combinations.
- Metrics: Pearson correlation, heatmap mean absolute difference, and all-zero heatmap frequency.

### Results

| Randomized layers | Mean Pearson* | Mean MAE | All-zero heatmaps |
|---|---:|---:|---:|
| Layer 4 | -0.118 | 0.317 | 1/80 |
| Layers 3–4 | -0.058 | 0.300 | 36/80 |
| Layers 2–4 | 0.042 | 0.290 | 40/80 |
| Layers 1–4 | 0.007 | 0.297 | 40/80 |

*Mean Pearson correlation excludes undefined values.

At the final two randomization stages, all 40 TN/FN heatmaps collapsed to zero, while none of the 40 TP/FP heatmaps did.

### Interpretation
Grad-CAM explanations are sensitive to parameter randomization in this experiment. The observed heatmap collapse is strongly associated with the explained class. All-zero heatmaps make Pearson correlation undefined, so correlation must be interpreted alongside heatmap difference and collapse frequency.

### Limitations
- One randomization seed.
- Stratified subset of 80 CIFAKE test images.
- Initial convolutional stem and classifier were not randomized.
- The mechanism causing class-dependent collapse has not been directly verified.
- This experiment alone does not establish explanation faithfulness.

### Artifacts
- results/gradcam_sanity_cumulative_80/sanity_metrics.csv
- results/figures/gradcam_zero_heatmaps.png
## November 19, 2026 — Grad-CAM Parameter Randomization

**Session:** Training reproducibility and Grad-CAM diagnostics

## 1. Training reproducibility

- Added configurable training parameters and random seed handling to `train_resnet.py`.
- Preserved the original trained ResNet18 checkpoint.
- Verified that the updated training script passes syntax checks.
- Committed and pushed the changes to GitHub (`389c964`).

**Limitation:** The original model has not been retrained with the updated script. Exact reproducibility across hardware and software versions is not yet established.

## 2. Pre-ReLU Grad-CAM investigation

**Research question:** Why do Grad-CAM heatmaps targeting the REAL class become blank after cumulative model parameter randomization?

**Hypothesis:** The raw Grad-CAM values become non-positive, causing ReLU to clip the entire heatmap to zero.

**Method:**
- Selected 80 CIFAKE test images: 20 TP, 20 TN, 20 FP, and 20 FN.
- Evaluated four cumulative ResNet18 randomization stages.
- Kept the explanation target fixed to the original trained model's predicted class.
- Captured raw Grad-CAM values before applying ReLU.
- Completed 320 image-stage comparisons.

**Results:**

| Randomization stage | Blank heatmaps |
|---|---:|
| Layer 4 | 1/80 |
| Layers 3–4 | 36/80 |
| Layers 2–4 | 40/80 |
| Layers 1–4 | 40/80 |

All 117 blank heatmaps had strictly negative pre-ReLU maximum values.

For one true-negative example with layers 2–4 randomized:
- Raw minimum: −0.0019263574
- Raw maximum: −0.0005139361
- After ReLU: all values equal zero.

**Conclusion:** ReLU clipping explains all observed blank heatmaps in this experiment.

## 3. Limitations

- The experiment identifies the immediate cause of blank maps, but not why randomization produces negative attributions.
- The 80-image sample was deliberately balanced across prediction outcomes and is not representative of overall test accuracy.
- Parameter sensitivity alone does not establish explanation faithfulness.
- Classification accuracy after randomization has not yet been measured.

## 4. Artifacts

- `gradcam.py`
- `gradcam_sanity_check.py`
- `visualize_prerelu.py`
- `results/gradcam_prerelu_80/sanity_metrics.csv`
- `results/figures/gradcam_prerelu_diagnostic.png`

**GitHub commit:** `cced71f`

## 5. Next steps

1. Set up Google Colab for cross-generator evaluation using a small balanced GenImage subset.
2. Measure classification accuracy after each randomization stage.
3. Continue evaluating Grad-CAM reliability and documenting limitations.

## November 26, 2026 — Experiment 1: CIFAKE model on GenImage BigGAN (n = 500 per class, seed 42)
Fairness table: all real images are JPEG (≈500×375); all fakes are PNG at 128×128.
- Original: balanced accuracy 49.3%, ROC-AUC 0.334, 97.9% called FAKE.
- Shrunk to 32×32: balanced accuracy 46.6%, AUC 0.464, 44.6% called FAKE.
- JPEG 96: no change (AUC 0.336).

Conclusion: an AUC below 0.5 means the model ranks real images as more fake than fakes. Matching sharpness (32 px) removes this, leaving chance-level performance. The model likely relies on sharpness/upscaling cues learned from 32 px CIFAKE images, not on generator traces. Consistent with dataset biases reported by Grommelt et al. (2024) and limited cross-generator transfer (Ojha et al., 2023).
Next: fine-tune on the BigGAN train split.

## November 26, 2026 — Experiment 2: fine-tuning on BigGAN, sizes not matched
Fine-tuned the CIFAKE ResNet-18 on the BigGAN train split (800 + 800, validation 200 + 200 from train).
- Original test images: balanced accuracy 83.4%, AUC 0.939.
- Both classes shrunk to 32 px: 49.8%, AUC 0.628, 99.6% called FAKE.

Conclusion: the high accuracy likely depends on image size (real ≈500×375, fake 128×128), not only on generator traces.
Next: match image sizes and repeat.

## November 26–27, 2026 — Experiment 3: size-matched fine-tuning on BigGAN
Fix: cropped every image to 128×128 (no resizing) before training and testing. 8 train and 3 test images smaller than 128 px were skipped.
Result on size-matched test images (n = 997):
- Balanced accuracy 72.4% (GPU run) and 73.5% (two CPU runs, identical); ROC-AUC 0.839 / 0.854.
- CIFAKE model on the same images: 50.9%, AUC 0.501.
- Improvement (CPU run): +22.6 pp, 95% bootstrap CI [+19.8, +25.3].
- CPU run: real recall 91.6%, fake recall 55.4%. At 32 px: 50.2%.
- The Drive checkpoint is from the CPU run.

Conclusion: the model can detect BigGAN images above chance when size is fair. About 10 pp of Experiment 2's accuracy came from the size shortcut. The result repeats across hardware.
Limitations: real images are crops of larger photos (zoom-level difference); reals keep original JPEG traces; tested on the training generator only.
Next: test this model on an unseen generator (ADM).
