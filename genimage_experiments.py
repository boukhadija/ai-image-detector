# GenImage experiments

# 1. Setup: packages, Drive, reproducibility
import importlib.util, subprocess, sys
if importlib.util.find_spec('datasets') is None:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'huggingface_hub'])

import hashlib, io, json, os, random, shutil, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from datasets import load_dataset, load_from_disk, Image as HFImage
from huggingface_hub import snapshot_download
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
from google.colab import drive

drive.mount('/content/drive')
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device, '| Torch:', torch.__version__)
if device.type == 'cpu':
    print('WARNING: no GPU. Choose Runtime -> Change runtime type -> T4 GPU.')



# 2. SETTINGS: the only cell you change between experiments
GENERATOR = 'BigGAN'      # 'BigGAN', 'ADM', 'Midjourney', ...
TRAIN = True              # False = only test the original CIFAKE model
SIZE_MATCH = True         # True = crop every image to CROP x CROP before resizing (fair size)
CROP = 128                # BigGAN's native size

N_TEST_PER_CLASS = 500    # held-out test images per class (official test split)
N_TRAIN_PER_CLASS = 800   # training images per class (official train split)
N_VAL_PER_CLASS = 200     # internal validation per class (cut from train)
HEAD_EPOCHS, LAYER4_EPOCHS = 1, 3
IMAGE_SIZE = 224
BATCH_SIZE = 32 if device.type == 'cuda' else 16
MAX_STREAM_ROWS = 100_000  # safety limit when streaming the large train split
SHUFFLE_BUFFER = 512

# Paths (derived from the settings, so runs never overwrite each other)
DATASET_ID = 'nebula/GenImage-arrow'
DRIVE_ROOT = Path('/content/drive/MyDrive/AI_Image_Detector')
BASELINE_PATH = DRIVE_ROOT / 'checkpoints' / 'resnet18_cifake.pt'
TEST_DIR = DRIVE_ROOT / 'genimage_samples' / f'{GENERATOR}_test_n{N_TEST_PER_CLASS}_seed{SEED}'
N_TOTAL_PER_CLASS = N_TRAIN_PER_CLASS + N_VAL_PER_CLASS
TRAIN_CACHE_DIR = DRIVE_ROOT / 'genimage_training_samples' / f'{GENERATOR}_train_n{N_TOTAL_PER_CLASS}_seed{SEED}'
TRAIN_ARCHIVE = TRAIN_CACHE_DIR / 'train_val_subset.zip'
LOCAL_SAMPLE_DIR = Path('/content/genimage_train_subset')

size_tag = f'crop{CROP}' if SIZE_MATCH else 'nocrop'
RUN_NAME = (f'{GENERATOR}_finetune_{size_tag}_n{N_TRAIN_PER_CLASS}_seed{SEED}' if TRAIN
            else f'{GENERATOR}_cifake_only_n{N_TEST_PER_CLASS}_seed{SEED}')
RESULTS_DIR = DRIVE_ROOT / 'results' / RUN_NAME
TUNED_PATH = DRIVE_ROOT / 'checkpoints' / f'resnet18_cifake_finetuned_biggan_{size_tag}_seed{SEED}.pt'

assert BASELINE_PATH.is_file(), f'Original CIFAKE checkpoint not found: {BASELINE_PATH}'
assert TUNED_PATH.resolve() != BASELINE_PATH.resolve()
for d in (TEST_DIR, RESULTS_DIR, LOCAL_SAMPLE_DIR):
    d.mkdir(parents=True, exist_ok=True)
if TRAIN:
    TRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
print('Run:', RUN_NAME)
print('Results folder:', RESULTS_DIR)
if TRAIN:
    print('New checkpoint:', TUNED_PATH)

# 3. Helpers shared by every step
def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()

def raw_bytes(field):
    """Original encoded bytes of a dataset image (keeps JPEG/PNG exactly as published)."""
    if isinstance(field, (bytes, bytearray)):
        return bytes(field)
    if isinstance(field, dict):
        if field.get('bytes') is not None:
            return bytes(field['bytes'])
        if field.get('path'):
            return Path(field['path']).read_bytes()
    raise TypeError(f'Unexpected image representation: {type(field)}')

def image_info(raw):
    with Image.open(io.BytesIO(raw)) as im:
        fmt, (w, h) = im.format or 'unknown', im.size
        im.verify()
    return fmt, w, h

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

def jpeg_roundtrip(image, quality=96):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert('RGB')

def match_size(image, training):
    """Crop to CROP x CROP without resizing (random crop for training, center crop otherwise)."""
    w, h = image.size
    if (w, h) == (CROP, CROP):
        return image
    left = random.randint(0, w - CROP) if training else (w - CROP) // 2
    top = random.randint(0, h - CROP) if training else (h - CROP) // 2
    return image.crop((left, top, left + CROP, top + CROP))

def load_model(path):
    # The previous fine-tuning checkpoint stores sklearn NumPy float64 metrics.
    # Explicitly allow only the required NumPy scalar/dtype types while keeping
    # PyTorch's safer weights_only=True mode. Do not use weights_only=False.
    numpy_safe_types = [np._core.multiarray.scalar, np.dtype,
                        type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(numpy_safe_types):
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
    assert ckpt['class_to_idx'] == {'fake': 0, 'real': 1}, ckpt['class_to_idx']
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(ckpt['model_state_dict'])
    return net.to(device).eval(), ckpt
print('Helpers ready.')

# 4. Test sample: balanced, reproducible, from the official TEST split (cached on Drive)
manifest_path = TEST_DIR / 'manifest.csv'
need = {'source_index', 'label', 'file_name', 'source_format', 'width', 'height'}
use_cached = False
if manifest_path.is_file():
    test_manifest = pd.read_csv(manifest_path)
    use_cached = (need.issubset(test_manifest.columns)
                  and len(test_manifest) == 2 * N_TEST_PER_CLASS
                  and all((TEST_DIR / f).is_file() for f in test_manifest['file_name']))

if use_cached:
    print('Using cached test sample:', manifest_path)
else:
    print(f'Downloading the official {GENERATOR} test split (large on first run)...')
    try:
        ds = load_dataset(DATASET_ID, f'{GENERATOR.lower()}-test', split='test')
    except Exception as exc:
        print(f'Config load failed ({type(exc).__name__}); trying the Arrow bundle...')
        snap = Path(snapshot_download(repo_id=DATASET_ID, repo_type='dataset',
                                      allow_patterns=f'data/test/{GENERATOR}/*'))
        ds = load_from_disk(str(snap / f'data/test/{GENERATOR}'))
    if isinstance(ds.features.get('image'), HFImage):
        ds = ds.cast_column('image', HFImage(decode=False))
    labels = np.asarray(ds['label'], dtype=np.int8)
    rng = np.random.default_rng(SEED)
    selected = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == y), size=N_TEST_PER_CLASS, replace=False) for y in (0, 1)]))
    rows = []
    for index in selected:
        row = ds[int(index)]
        raw = raw_bytes(row['image'])
        fmt, w, h = image_info(raw)
        fname = f'row_{int(index):06d}_label_{int(row["label"])}.img'
        (TEST_DIR / fname).write_bytes(raw)
        rows.append({'source_index': int(index), 'label': int(row['label']), 'file_name': fname,
                     'source_image_path': str(row.get('image_path', '')),
                     'source_format': fmt, 'width': w, 'height': h, 'generator': GENERATOR})
    test_manifest = pd.DataFrame(rows)
    test_manifest.to_csv(manifest_path, index=False)
    del ds
    print('Saved test sample:', manifest_path)

test_manifest = test_manifest.sort_values('source_index').reset_index(drop=True)
assert test_manifest['label'].value_counts().to_dict() == {0: N_TEST_PER_CLASS, 1: N_TEST_PER_CLASS}
test_hashes = {sha256_bytes((TEST_DIR / f).read_bytes()) for f in test_manifest['file_name']}

print('\nFAIRNESS TABLE (test) — format by class (0=REAL, 1=FAKE)')
print(test_manifest.groupby(['label', 'source_format']).size().to_string())
print('\nFAIRNESS TABLE (test) — median size by class')
print(test_manifest.groupby('label')[['width', 'height']].median().to_string())
test_manifest.groupby(['label', 'source_format']).size().rename('count').reset_index().to_csv(
    RESULTS_DIR / 'fairness_test_format.csv', index=False)
test_manifest.groupby('label')[['width', 'height']].describe().to_csv(RESULTS_DIR / 'fairness_test_size.csv')

# 5. Training sample: from the official TRAIN split only (skipped when TRAIN = False)
if TRAIN:
    manifest_file = LOCAL_SAMPLE_DIR / 'manifest.csv'

    def cache_valid(frame):
        expected = {('train', 0): N_TRAIN_PER_CLASS, ('train', 1): N_TRAIN_PER_CLASS,
                    ('val', 0): N_VAL_PER_CLASS, ('val', 1): N_VAL_PER_CLASS}
        counts = {(str(s), int(y)): int(n) for (s, y), n in frame.groupby(['split', 'label']).size().items()}
        return (counts == expected and frame['sha256'].is_unique
                and all((LOCAL_SAMPLE_DIR / str(f)).is_file() for f in frame['file_name'])
                and not (set(frame['sha256']) & test_hashes))

    cache_ok = False
    if TRAIN_ARCHIVE.is_file():
        print('Restoring cached training images from Drive...')
        with zipfile.ZipFile(TRAIN_ARCHIVE) as archive:
            archive.extractall(LOCAL_SAMPLE_DIR)
        if manifest_file.is_file():
            train_manifest = pd.read_csv(manifest_file)
            cache_ok = cache_valid(train_manifest)

    if not cache_ok:
        print('Streaming the TRAIN split (first run transfers a lot of data)...')
        stream = load_dataset(DATASET_ID, f'{GENERATOR.lower()}-train', split='train', streaming=True)
        stream = stream.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)
        rows, seen, counts, scanned = [], set(test_hashes), {0: 0, 1: 0}, 0
        for row in stream:
            scanned += 1
            if scanned > MAX_STREAM_ROWS:
                break
            y = int(row['label'])
            if y not in (0, 1) or counts[y] >= N_TOTAL_PER_CLASS:
                continue
            raw = raw_bytes(row['image'])
            digest = sha256_bytes(raw)
            if digest in seen:          # exact duplicates of test images are never used
                continue
            try:
                fmt, w, h = image_info(raw)
            except Exception:
                continue
            seen.add(digest)
            fname = f'label_{y}_{counts[y]:05d}_{digest[:12]}.img'
            (LOCAL_SAMPLE_DIR / fname).write_bytes(raw)
            rows.append({'file_name': fname, 'label': y, 'sha256': digest,
                         'source_image_path': str(row.get('image_path', '')),
                         'source_format': fmt, 'width': w, 'height': h, 'generator': GENERATOR})
            counts[y] += 1
            if all(counts[k] >= N_TOTAL_PER_CLASS for k in (0, 1)):
                break
        if any(counts[k] < N_TOTAL_PER_CLASS for k in (0, 1)):
            raise RuntimeError(f'Not enough TRAIN images after {scanned} rows: {counts}. '
                               'Never substitute test images; raise MAX_STREAM_ROWS.')
        train_manifest = pd.DataFrame(rows)
        rng = np.random.default_rng(SEED)
        train_manifest['split'] = ''
        for y in (0, 1):
            idx = train_manifest.index[train_manifest['label'].eq(y)].to_numpy()
            rng.shuffle(idx)
            train_manifest.loc[idx[:N_TRAIN_PER_CLASS], 'split'] = 'train'
            train_manifest.loc[idx[N_TRAIN_PER_CLASS:], 'split'] = 'val'
        train_manifest.to_csv(manifest_file, index=False)
        assert cache_valid(train_manifest)
        local_zip = Path('/content/train_val_subset.zip')
        with zipfile.ZipFile(local_zip, 'w', compression=zipfile.ZIP_STORED) as archive:
            archive.write(manifest_file, arcname='manifest.csv')
            for f in train_manifest['file_name']:
                archive.write(LOCAL_SAMPLE_DIR / f, arcname=str(f))
        shutil.copy2(local_zip, TRAIN_ARCHIVE)
        print('Cached training images at:', TRAIN_ARCHIVE)

    if SIZE_MATCH:
        too_small = (train_manifest['width'] < CROP) | (train_manifest['height'] < CROP)
        print(f'Train/val images skipped (smaller than {CROP} px):', int(too_small.sum()))
        train_manifest = train_manifest.loc[~too_small].reset_index(drop=True)
    print('\nTrain/val images used (0=REAL, 1=FAKE):')
    print(train_manifest.groupby(['split', 'label']).size().to_string())
    print('\nFAIRNESS TABLE (train) — format and median size by class')
    print(train_manifest.groupby(['label', 'source_format']).size().to_string())
    print(train_manifest.groupby('label')[['width', 'height']].median().to_string())
    train_manifest.to_csv(RESULTS_DIR / 'train_val_manifest.csv', index=False)
else:
    print('TRAIN = False: skipping the training sample.')

# 6. Fine-tune: classifier head, then layer4; best epoch chosen on internal validation only
def prepare_training_image(image):
    image = image.convert('RGB')
    if SIZE_MATCH:
        image = match_size(image, training=True)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    if random.random() < 0.5:   # same random resolution change for both classes
        small = random.choice([64, 96] if SIZE_MATCH else [64, 96, 128, 160])
        image = image.resize((small, small), Image.Resampling.BICUBIC)
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    image = jpeg_roundtrip(image, quality=random.randint(75, 98))
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
    return normalize(image)

def prepare_validation_image(image):
    image = image.convert('RGB')
    if SIZE_MATCH:
        image = match_size(image, training=False)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    return normalize(jpeg_roundtrip(image, quality=96))

class TrainValDataset(Dataset):
    def __init__(self, frame, split):
        self.frame = frame.loc[frame['split'].eq(split)].reset_index(drop=True)
        self.training = split == 'train'
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        r = self.frame.iloc[i]
        with Image.open(LOCAL_SAMPLE_DIR / r['file_name']) as im:
            image = im.convert('RGB')
        x = prepare_training_image(image) if self.training else prepare_validation_image(image)
        return x, 1 - int(r['label'])   # GenImage real=0/fake=1 -> model fake=0/real=1

def set_trainable(net, phase):
    for p in net.parameters():
        p.requires_grad = False
    for p in net.fc.parameters():
        p.requires_grad = True
    if phase == 'layer4':
        for p in net.layer4.parameters():
            p.requires_grad = True
    net.train()
    for m in net.modules():          # keep BatchNorm statistics fixed on a small dataset
        if isinstance(m, nn.BatchNorm2d):
            m.eval()

def run_epoch(net, loader, optimizer=None, phase=None):
    training = optimizer is not None
    if training:
        set_trainable(net, phase)
    else:
        net.eval()
    total, n, ys, preds, pfake = 0.0, 0, [], [], []
    with (torch.enable_grad() if training else torch.inference_mode()):
        for x, t in loader:
            x, t = x.to(device), t.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = nn.functional.cross_entropy(logits, t)
            if training:
                loss.backward(); optimizer.step()
            probs = torch.softmax(logits.detach(), dim=1)
            total += loss.item() * len(t); n += len(t)
            ys += (1 - t).cpu().tolist()
            preds += (probs.argmax(1) == 0).int().cpu().tolist()
            pfake += probs[:, 0].cpu().tolist()
    return {'loss': total / n, 'balanced_accuracy': balanced_accuracy_score(ys, preds),
            'roc_auc': roc_auc_score(ys, pfake)}

if TRAIN:
    if SIZE_MATCH:
        for f in train_manifest['file_name'].head(50):
            with Image.open(LOCAL_SAMPLE_DIR / f) as im:
                assert match_size(im.convert('RGB'), training=False).size == (CROP, CROP)
        print(f'Size matching OK: every image is {CROP}x{CROP} before resizing.')
    train_loader = DataLoader(TrainValDataset(train_manifest, 'train'), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=device.type == 'cuda')
    val_loader = DataLoader(TrainValDataset(train_manifest, 'val'), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
    net, _ = load_model(BASELINE_PATH)
    history, best = [], (-1.0, -1.0, None)
    epoch = 0
    for phase, n_epochs in [('head', HEAD_EPOCHS), ('layer4', LAYER4_EPOCHS)]:
        set_trainable(net, phase)
        if phase == 'head':
            opt = torch.optim.AdamW(net.fc.parameters(), lr=1e-3, weight_decay=1e-4)
        else:
            opt = torch.optim.AdamW([{'params': net.layer4.parameters(), 'lr': 1e-5},
                                     {'params': net.fc.parameters(), 'lr': 1e-4}], weight_decay=1e-4)
        for _ in range(n_epochs):
            epoch += 1
            tr = run_epoch(net, train_loader, opt, phase)
            va = run_epoch(net, val_loader)
            history.append({'epoch': epoch, 'phase': phase,
                            **{f'train_{k}': v for k, v in tr.items()},
                            **{f'val_{k}': v for k, v in va.items()}})
            print(f"Epoch {epoch} ({phase}): train bal={100*tr['balanced_accuracy']:.1f}% "
                  f"val bal={100*va['balanced_accuracy']:.1f}% val AUC={va['roc_auc']:.3f}")
            if (va['balanced_accuracy'], va['roc_auc']) > best[:2]:
                best = (va['balanced_accuracy'], va['roc_auc'], epoch)
                torch.save({'model_state_dict': {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                            'class_to_idx': {'fake': 0, 'real': 1}, 'generator': GENERATOR,
                            'training_split': 'train', 'size_match': SIZE_MATCH,
                            'crop': CROP if SIZE_MATCH else None, 'seed': SEED,
                            'best_epoch': int(epoch), 'val_balanced_accuracy': float(va['balanced_accuracy']),
                            'val_roc_auc': float(va['roc_auc']), 'baseline_checkpoint': str(BASELINE_PATH)},
                           TUNED_PATH)
                print('  Saved best internal-validation checkpoint.')
    pd.DataFrame(history).to_csv(RESULTS_DIR / 'training_history.csv', index=False)
    print(f'Best epoch {best[2]}: val balanced accuracy {100*best[0]:.1f}%, AUC {best[1]:.3f}')
else:
    print('TRAIN = False: no training.')

# 7. Test every model on the SAME held-out images under the same conditions
CONDITIONS = {
    'matched_crop128': f'Center-crop to {CROP} (fair size), JPEG 96 -> 224',
    'original_to_224': 'Original image -> 224',
    'jpeg96_to_224': 'Resize 224, JPEG 96',
    'downsample_32_to_224': 'Downsample 32 -> 224',
}

def test_transform(image, condition):
    image = image.convert('RGB')
    if condition == 'matched_crop128':
        image = jpeg_roundtrip(match_size(image, training=False), quality=96)
    elif condition == 'jpeg96_to_224':
        image = jpeg_roundtrip(image.resize((224, 224), Image.Resampling.BILINEAR), quality=96)
    elif condition == 'downsample_32_to_224':
        image = image.resize((32, 32), Image.Resampling.BICUBIC)
    return normalize(image.resize((224, 224), Image.Resampling.BILINEAR))

class TestDataset(Dataset):
    def __init__(self, frame, condition):
        self.frame, self.condition = frame.reset_index(drop=True), condition
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        r = self.frame.iloc[i]
        with Image.open(TEST_DIR / str(r['file_name'])) as im:
            x = test_transform(im, self.condition)
        return x, int(r['label']), int(r['source_index'])

def score(frame):
    y, p, prob = frame['true_label'].to_numpy(int), frame['pred_label'].to_numpy(int), frame['p_fake'].to_numpy(float)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    conf, correct = np.maximum(prob, 1 - prob), (y == p)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        m = (conf >= lo) & ((conf <= hi) if hi == 1 else (conf < hi))
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {'n': len(frame), 'balanced_accuracy_pct': round(100 * balanced_accuracy_score(y, p), 2),
            'roc_auc': round(float(roc_auc_score(y, prob)), 3),
            'real_recall_pct': round(100 * tn / (tn + fp), 2), 'fake_recall_pct': round(100 * tp / (tp + fn), 2),
            'fake_prediction_pct': round(100 * (tp + fp) / len(frame), 2),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp), 'ece_10_bins': round(float(ece), 4)}

models_to_test = {'CIFAKE_original': load_model(BASELINE_PATH)[0]}
if TRAIN or TUNED_PATH.is_file():
    models_to_test[f'finetuned_{size_tag}'] = load_model(TUNED_PATH)[0]

too_small_test = (test_manifest['width'] < CROP) | (test_manifest['height'] < CROP)
print(f'Test images smaller than {CROP} px (left out of matched_crop128 only):', int(too_small_test.sum()))

frames, summary_rows = [], []
for condition in CONDITIONS:
    frame = test_manifest.loc[~too_small_test] if condition == 'matched_crop128' else test_manifest
    loader = DataLoader(TestDataset(frame, condition), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    recs = {name: [] for name in models_to_test}
    with torch.inference_mode():
        for x, ys, ids in loader:
            x = x.to(device)
            for name, mdl in models_to_test.items():
                probs = torch.softmax(mdl(x), dim=1).cpu().numpy()
                for y, sid, pr in zip(ys.tolist(), ids.tolist(), probs):
                    recs[name].append({'model': name, 'condition': condition, 'source_index': sid,
                                       'true_label': y, 'pred_label': int(pr.argmax() == 0), 'p_fake': float(pr[0])})
    for name, rows in recs.items():
        df = pd.DataFrame(rows)
        frames.append(df)
        summary_rows.append({'model': name, 'condition': condition, **score(df)})

summary_df = pd.DataFrame(summary_rows)
all_preds = pd.concat(frames, ignore_index=True)
summary_df.to_csv(RESULTS_DIR / 'summary.csv', index=False)
all_preds.to_csv(RESULTS_DIR / 'all_predictions.csv', index=False)
print(f'\nRESULTS — {RUN_NAME} (GenImage: 0=REAL, 1=FAKE)')
print(summary_df[['model', 'condition', 'n', 'balanced_accuracy_pct', 'roc_auc', 'real_recall_pct',
                  'fake_recall_pct', 'fake_prediction_pct', 'ece_10_bins']].to_string(index=False))

# 8. Uncertainty, figure and report
rng = np.random.default_rng(SEED + 1)
paired_rows = []
if TRAIN:
    tuned_name = f'finetuned_{size_tag}'
    for condition in CONDITIONS:
        sub = all_preds[all_preds['condition'].eq(condition)]
        base = sub[sub['model'].eq('CIFAKE_original')].sort_values('source_index')
        fine = sub[sub['model'].eq(tuned_name)].sort_values('source_index')
        assert base['source_index'].tolist() == fine['source_index'].tolist()
        y = base['true_label'].to_numpy(int)
        bc, fc = base['pred_label'].to_numpy(int) == y, fine['pred_label'].to_numpy(int) == y
        real_ids, fake_ids = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        diffs = []
        for _ in range(1000):
            ri, fi = rng.choice(real_ids, len(real_ids)), rng.choice(fake_ids, len(fake_ids))
            diffs.append(50 * ((fc[ri].mean() - bc[ri].mean()) + (fc[fi].mean() - bc[fi].mean())))
        delta = 50 * ((fc[real_ids].mean() - bc[real_ids].mean()) + (fc[fake_ids].mean() - bc[fake_ids].mean()))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        paired_rows.append({'condition': condition, 'balanced_accuracy_change_pp': round(float(delta), 2),
                            'ci95_low_pp': round(float(lo), 2), 'ci95_high_pp': round(float(hi), 2)})
    pd.DataFrame(paired_rows).to_csv(RESULTS_DIR / 'paired_bootstrap.csv', index=False)
    print('FINE-TUNED minus ORIGINAL, balanced accuracy (percentage points, 95% bootstrap CI):')
    print(pd.DataFrame(paired_rows).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
for ax, metric, title, ylim in [(axes[0], 'balanced_accuracy_pct', 'Balanced accuracy (%)', (0, 100)),
                                (axes[1], 'roc_auc', 'ROC AUC', (0, 1))]:
    wide = summary_df.pivot(index='condition', columns='model', values=metric).reindex(list(CONDITIONS))
    xs, width = np.arange(len(wide)), 0.8 / len(wide.columns)
    for k, col in enumerate(wide.columns):
        ax.bar(xs + (k - (len(wide.columns) - 1) / 2) * width, wide[col], width=width, label=col)
    ax.axhline(50 if metric == 'balanced_accuracy_pct' else 0.5, color='gray', linestyle='--', linewidth=1)
    ax.set_xticks(xs, [c.replace('_to_224', '').replace('_', '\n') for c in wide.index])
    ax.set_ylim(*ylim); ax.set_title(title); ax.legend(fontsize=8)
fig.suptitle(f'GenImage {GENERATOR} test — {RUN_NAME}')
fig.savefig(RESULTS_DIR / 'results.png', dpi=170)
plt.show(); plt.close(fig)

report = {'run': RUN_NAME, 'generator': GENERATOR, 'train': TRAIN, 'size_match': SIZE_MATCH,
          'crop': CROP if SIZE_MATCH else None, 'seed': SEED, 'dataset': DATASET_ID,
          'test_images_per_class': N_TEST_PER_CLASS,
          'train_images_per_class': N_TRAIN_PER_CLASS if TRAIN else 0,
          'original_checkpoint': str(BASELINE_PATH),
          'finetuned_checkpoint': str(TUNED_PATH) if TRAIN else None,
          'results': summary_rows, 'paired_change': paired_rows,
          'limitations': [
              'Small samples; results are preliminary, not a full benchmark.',
              'Streaming shuffle is not a uniform sample of the full train split.',
              'Re-encoding cannot remove existing JPEG traces in real images.',
              'With size matching, real images are 128 px crops (part of the photo); small images are skipped.',
              'Hash checks catch exact duplicates only, not near-duplicates.',
              'Testing on the training generator does not show cross-generator generalization.']}
(RESULTS_DIR / 'report.json').write_text(json.dumps(report, indent=2))
print('\nAll results saved to:', RESULTS_DIR)