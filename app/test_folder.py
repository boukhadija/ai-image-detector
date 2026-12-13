"""Test the app's detector on a folder of your own images (the real-world test).

Folder layout (file names start with where the image came from):
    wild_test/
      real/   phone_01.jpg, screenshot_01.png, social_01.jpg, ...
      fake/   gen_01.png,   screenshot_01.png, social_01.jpg, ...

Run from the repo folder:
    python -m app.test_folder path/to/wild_test
    python -m app.test_folder path/to/wild_test --artifacts artifacts --out results/wild_test.csv

It uses exactly the same code as the web app (Detector.predict), prints one line per image,
a summary by source, and the confident mistakes, and saves everything to a CSV file.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from app.detector import Detector, InvalidImageError

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic"}
ANSWERS = ("real", "fake")


def source_of(path: Path) -> str:
    """'phone_01.jpg' -> 'phone'. Files without a prefix go to 'other'."""
    return path.stem.split("_")[0].lower() if "_" in path.stem else "other"


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:5.1f}%" if whole else "   — "


def summarize(rows: list[dict], key) -> None:
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    print(f"  {'group':22s} {'images':>6s} {'answered':>9s} {'right when answered':>20s} {'right overall':>14s}")
    for name in sorted(groups):
        g = groups[name]
        answered = [r for r in g if r["decision"] in ANSWERS]
        right = [r for r in answered if r["decision"] == r["truth"]]
        print(f"  {name:22s} {len(g):6d} {pct(len(answered), len(g)):>9s} "
              f"{pct(len(right), len(answered)):>20s} {pct(len(right), len(g)):>14s}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder with real/ and fake/ inside")
    parser.add_argument("--artifacts", default="artifacts", help="folder with the model files")
    parser.add_argument("--out", type=Path, default=Path("results/wild_test.csv"), help="CSV file to write")
    parser.add_argument("--device", default=None, help="cpu, cuda or mps (default: cuda if available)")
    args = parser.parse_args()

    files = [(p, truth) for truth in ("real", "fake") for p in sorted((args.folder / truth).glob("*"))
             if p.suffix.lower() in IMAGE_TYPES]
    if not files:
        raise SystemExit(f"No images found in {args.folder}/real or {args.folder}/fake")

    detector = Detector.from_artifacts(args.artifacts, device=args.device)
    print(f"Model {detector.model_version} | crops {detector.rules.crops} | {len(files)} images\n")

    rows = []
    for path, truth in files:
        try:
            result = detector.predict(path.read_bytes())
            row = {"file": f"{truth}/{path.name}", "truth": truth, "source": source_of(path),
                   "decision": result["decision"], "p_fake": result["p_fake"],
                   "clip": result["scores"]["clip"], "npr": result["scores"]["npr"],
                   "sharpness": result["checks"]["sharpness"], "min_side": result["checks"]["min_side"],
                   "width": result["image"]["width"], "height": result["image"]["height"],
                   "format": result["image"]["format"], "error": ""}
        except InvalidImageError as error:
            row = {"file": f"{truth}/{path.name}", "truth": truth, "source": source_of(path),
                   "decision": "error", "p_fake": None, "error": str(error)}
        rows.append(row)
        mark = ("RIGHT" if row["decision"] == truth else "WRONG") if row["decision"] in ANSWERS else "-"
        p = f"{row['p_fake']:.3f}" if row["p_fake"] is not None else "  -  "
        print(f"  {row['file']:40s} {row['decision']:11s} p_fake={p}  {mark}  {row['error']}")

    print("\nBy true label and source:")
    summarize(rows, lambda r: f"{r['truth']} / {r['source']}")
    print("\nBy true label:")
    summarize(rows, lambda r: r["truth"])
    print("\nAll images:")
    summarize(rows, lambda r: "all")

    print("\nWhat the app said (count):")
    for truth in ("real", "fake"):
        counts = defaultdict(int)
        for r in rows:
            if r["truth"] == truth:
                counts[r["decision"]] += 1
        print(f"  {truth}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    mistakes = sorted((r for r in rows if r["decision"] in ANSWERS and r["decision"] != r["truth"]),
                      key=lambda r: -abs(r["p_fake"] - 0.5))
    print("\nMistakes, most confident first:" if mistakes else "\nNo mistakes on answered images.")
    for r in mistakes:
        print(f"  {r['file']:40s} said {r['decision']} with p_fake={r['p_fake']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "truth", "source", "decision", "p_fake", "clip", "npr", "sharpness", "min_side",
              "width", "height", "format", "error"]
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
