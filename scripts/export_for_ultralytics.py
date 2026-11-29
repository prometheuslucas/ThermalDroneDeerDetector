"""
scripts/export_for_ultralytics.py
---------------------------------
Export the CURRENT train/val/test split as an Ultralytics-ready
dataset, so a YOLO baseline can be trained on byte-identical data.

Why this exists rather than "just point YOLO at dataset/":

1. Ultralytics reads label files literally. The raw labels still carry
   the source class IDs (0 = deer, 1 = Person, 2 = roe-deer), and this
   project resolves them at load time through ClassPolicy. Pointed at
   the raw folders, YOLO would learn a 3-class problem including
   "Person" -- not the same task. This script applies the same
   ClassPolicy and writes single-class labels (all deer -> 0).

2. The split must be the SAME split, not a re-derived one. Re-running
   any splitter on the other machine risks different train/test
   membership (grouping, caps, pinned flights), which would make the
   comparison meaningless. This copies the existing split folders
   as-is, so the pin rules and every other decision are already
   baked in.

Output layout (Ultralytics standard):

    <out>/
      data.yaml
      images/{train,val,test}/...
      labels/{train,val,test}/...

Usage:
    python scripts/export_for_ultralytics.py --output ../yolo_dataset
    python scripts/export_for_ultralytics.py --output ../yolo_dataset --zip
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml

# Runs from scripts/, so put the project root on the path before
# importing project modules.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.config_loader import load_config
from data.class_policy import ClassPolicy

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def convert_label(src: Path, dst: Path, policy: ClassPolicy) -> tuple[int, int]:
    """Rewrite one YOLO label file through the class policy.

    Returns (kept_boxes, dropped_boxes). A file with no surviving boxes
    is still written (empty) -- Ultralytics treats an empty label file
    as an explicit background image, which is exactly what the dropped
    'Person' frames and the mined bg_ frames are meant to be.
    """
    kept, dropped = [], 0
    if src.exists():
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
            except ValueError:
                continue
            if policy.is_deer(class_id):
                kept.append("0 " + " ".join(parts[1:5]))
            else:
                dropped += 1
    dst.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return len(kept), dropped


def main() -> None:
    """Copy the current split into an Ultralytics dataset folder with single-class labels."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", required=True,
                        help="Destination folder for the YOLO dataset.")
    parser.add_argument("--zip", action="store_true",
                        help="Also produce <output>.zip for transfer.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    policy = ClassPolicy.from_config(cfg)
    base = Path(cfg["data"]["images_dir"].replace("/images", "").replace("\\images", ""))
    out = Path(args.output)

    totals = {}
    for split in ("train", "val", "test"):
        src_img = base / split / "images"
        src_lbl = base / split / "labels"
        if not src_img.exists():
            raise SystemExit(f"{src_img} not found -- run prepare_and_train.py first "
                             f"so the split exists.")

        dst_img = out / "images" / split
        dst_lbl = out / "labels" / split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        n_img = n_box = n_drop = n_bg = 0
        for img in sorted(src_img.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(img, dst_img / img.name)
            kept, dropped = convert_label(src_lbl / (img.stem + ".txt"),
                                          dst_lbl / (img.stem + ".txt"), policy)
            n_img += 1
            n_box += kept
            n_drop += dropped
            n_bg += (kept == 0)

        totals[split] = (n_img, n_box, n_bg, n_drop)
        print(f"{split:5}: {n_img:5} images, {n_box:5} deer boxes, "
              f"{n_bg:4} background images, {n_drop} non-deer boxes dropped")

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "deer"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False),
                                   encoding="utf-8")

    (out / "SPLIT_PROVENANCE.txt").write_text(
        "Exported from the ThermalDroneDeerDetector project's EXISTING split.\n"
        "Do NOT re-split: train/val/test membership here already reflects\n"
        "grouped splitting (no video-frame leakage), max_images_per_group,\n"
        "and the pin rules (unrepresentative flights forced to train,\n"
        "selected by measured density/contrast, not by hand).\n"
        f"pin_policy: {cfg['data'].get('pin_policy')}\n"
        f"class policy: deer={cfg['class_policy']['deer_class_ids']} "
        f"ignored={cfg['class_policy']['ignore_class_ids']} -> single class 0=deer\n"
        f"counts (images, deer boxes, background images, dropped boxes): {totals}\n",
        encoding="utf-8")

    print(f"\nWrote {out / 'data.yaml'} and {out / 'SPLIT_PROVENANCE.txt'}")

    if args.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out)
        size_mb = Path(archive).stat().st_size / 1024 ** 2
        print(f"Wrote {archive} ({size_mb:.0f} MB) -- copy this to the YOLO machine.")


if __name__ == "__main__":
    main()
