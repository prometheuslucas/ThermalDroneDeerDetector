# ThermalDroneDeerDetector — Custom CNN for Thermal Drone Imagery

Every year fawns (Rehkitze) are killed by mowing because they lie still and
flat in the grass. Drones with thermal cameras already help to find them, and
YOLO models looked like the problem was solved. I wanted to see the limits
myself, and to see how a CNN works instead of using a black box, so I built a
deer detector from scratch under self-imposed limits:

- **From scratch**, to learn and understand what is inside a detector.
- **No pretrained weights**, to know where the results come from.
- **Under 2 million parameters**, as a budget for a Jetson on the drone (1.87M).
- **One class, recall before precision**: a missed fawn can die, a false alarm
  costs a short walk.

The detector is a single-stage, anchor-based CNN with a grid output at one
scale, written in PyTorch without a detection library: 624 px input, 78 × 78
grid. It is compared with Ultralytics YOLO26 under identical conditions: same
data, same split, one scorer for all models from raw predictions, 7 seeds per
model. Every claim is checked by measuring, on both sides.

**In one line:** on the hand-audited dataset it reaches AP@0.5 0.581 against
0.743 for YOLO26n trained from scratch; more data helps within one
environment, but not across environments.

Project: *KI-gestützte Erkennung von Wildtieren in Wärmebildern von Drohnen*
(MLDL, TH Köln). Method, data, results and the comparison are described in the
project documentation, which is submitted separately. The YOLO26 training code
is in the companion repository
[UltraThermalDroneDeerDetector](https://github.com/prometheuslucas/UltraThermalDroneDeerDetector).

## Setup

```bash
pip install -r requirements.txt
pytest
```

On a GPU server install the CUDA build of torch first (see the comment in
`requirements.txt`).

## Data

The dataset is not included in this repository. The hand-audited dataset is
published separately on Hugging Face as
[**Thermal Drone Deer (hand-audited)**](https://huggingface.co/datasets/prometheuslucas/ThermalDroneDeer),
already split: copy its `train/`, `val/` and `test/` folders into `dataset/`
and train with `--skip-split` to use exactly the reported split.

To split from scratch instead, `config/config.yaml` expects the merged source
images in `dataset/images` and YOLO-format labels in `dataset/labels`
(class 0 = deer, 1 = person, 2 = roe deer; persons are dropped and both deer
classes become one class, see `class_policy` in the config).

| File names | Source |
|---|---|
| `DJI_…` | Roboflow Universe, cininja, *Thermal-drone-deer-fox-detection* (CC BY 4.0) |
| `vlcsnap…` | Roboflow Universe, Thermal drone imaging for wildlife monitoring, *Roe deer* (CC BY 4.0) |
| `youtube…` | Roboflow Universe, Edward Thomson, *Thermal deer* (CC BY 4.0) |
| `deer butting…` | Roboflow Universe, Ed, *Thermal deer* (CC BY 4.0) |
| `bambi_flight…` | Frames extracted from the BAMBI flight recordings (Zenodo, CC BY 4.0) and checked by hand |
| `bg_…` | Empty background crops mined from image borders (`notebooks/04_mine_backgrounds.ipynb`) |

The second dataset, **BAMBI Frames** (BAMBI Detection Dataset, Zenodo record
15773102, CC BY 4.0, 19,252 frames), is kept separate and has its own config:
`config/config_bambi_frames.yaml`.

Training saves `checkpoints/best_ap.pt` (highest validation AP@0.5, used for
every reported result) and `checkpoints/best.pt` (lowest validation loss).

## Paths to set

The repository contains no machine-specific paths. The configs expect the data
inside the repository (`dataset/images`, `dataset/labels`; for BAMBI Frames see
the comment at the top of `config/config_bambi_frames.yaml`). Only notebook 05
reads results that live outside it; fill in these two placeholders there:

| Notebook cell | Setting | Value |
|---|---|---|
| `05_model_comparison`, setup cell | `PREDICTIONS_DIR` (now `REPLACE_WITH_PREDICTIONS_DIR`) | Folder with the prediction dumps of the audited-dataset runs (`evaluate.py --dump-predictions`, `export_predictions.py` in UltraThermalDroneDeerDetector) |
| `05_model_comparison`, section 8 | `BAMBI_DIR` (now `REPLACE_WITH_BAMBI_RESULTS_DIR`) | Folder with the BAMBI Frames dumps: `predictions_audtrained_on_bambi/` and `Bambi big dataset/` (server runs, audited-trained detector, probe), plus the score cache `notebook05_bambi_scores.json` |

Both cells stop with a message if the placeholder is still there or the folder
does not exist.

## Workflow

1. **Split and train:** `python prepare_and_train.py`
   - Filters non-thermal (RGB/composite) images first (`--no-filter-grayscale`
     to turn off).
   - Splits by source video/flight (`data/splitter.py`): large groups are
     capped at 50 evenly spaced frames, herds (≥ 5 deer per frame) and
     inverted contrast are pinned to training (`data/pin_policy.py`), the
     rest is shuffled with a seed into 10% test / 15% validation.
   - A manifest records sources and settings; the split is rebuilt only when
     they change. `--skip-split` never re-splits, `--split-only` builds the
     split and exits.
   - Anchors are computed by k-means on the training split at every start
     (`auto_anchors`) and stored in the checkpoint.
2. **Evaluate:** `python evaluate.py --checkpoint checkpoints/best_ap.pt`
   - `--dump-predictions` writes raw per-image predictions (0.05 confidence
     floor) for the shared scorer; `--no-annotated` skips the annotated images.
   - `notebooks/03_evaluate.ipynb` is the interactive version.
3. **Compare models:** `python compare_predictions.py <folder with dumps> [--per-group]`
   - One matcher, one threshold sweep and one grouping for every model
     (ours and YOLO26). Every reported number comes from this scorer, each
     model at its own best-F1 threshold.
4. **Predict:** `python predict.py --source <image_or_folder> --checkpoint checkpoints/best_ap.pt`
5. **Export for Jetson:** `python export_jetson.py --checkpoint checkpoints/best_ap.pt`
   - ONNX model plus `deploy_meta.json` (anchors, grid size, threshold).
     Speed on a Jetson was not measured.

Every script defaults to the laptop config. Evaluate, predict and export with
the config the checkpoint was trained with, e.g. `--config config/config_server.yaml`
for the reported model; the anchors and the neighbour-cell mode are read from
the checkpoint itself.

Other tools:

| Tool | Purpose |
|---|---|
| `compare_runs.py` | Overview of all training runs (current and archived) |
| `plot_history.py` | Loss and AP curves from `history.json`, works over SSH |
| `scripts/make_run_config.py` | Variant configs for parallel server runs (own checkpoint and log folders) |
| `scripts/export_for_ultralytics.py` | Exports the current split with single-class labels for YOLO |
| `scripts/audit_label_classes.py` | Counts class IDs across label files after merging datasets |
| `scripts/invert_polarity.py` | Converts black-hot thermal images to white-hot |

Notebooks: `01_eda` (box sizes, balance), `02_anchor_kmeans` (anchor
exploration; training computes anchors itself), `03_evaluate`,
`04_mine_backgrounds`, `05_model_comparison` (comparison tables and figures
for both datasets; needs the prediction dumps of the training runs, which are
not included). `figures/` holds the figures it produced.

## Configs

`config/config_server.yaml` is the full configuration of the reported results
and documents every setting. The other configs start from it with
`base: config_server.yaml` and list only what they change
(`config/config_loader.py` merges them; a misspelt key is an error).

| Config | Use | Changes from `config_server.yaml` |
|---|---|---|
| `config/config_server.yaml` | Reported results: 624 px, base 64 / head 384 channels, 1.87M parameters | — |
| `config/config.yaml` | Laptop (GTX 1080), the default of every script | 416 px, base 32 / head 256 channels (0.74M parameters), smaller batch, no EMA |
| `config/config_bambi_frames.yaml` | BAMBI Frames on a GPU server | No per-flight cap, own checkpoint and log folders |
| `config/config_baseline.yaml` | Original architecture, for the ablation | Laptop scale with every improvement switched off |

## Architecture

- **Backbone:** 3 blocks, each conv 3×3 → BatchNorm → residual shortcut →
  LeakyReLU → squeeze-and-excitation → (Dropout2d) → max-pool 2×2. Dilation
  1, 2, 4. 624 px → 312 → 156 → 78.
- **Head:** 1×1 conv → 3×3 conv → 1×1 conv to 3 anchors × (x, y, w, h,
  confidence) per cell of the 78 × 78 grid.
- **Training:** focal loss, neighbour-cell assignment (3× positives),
  scale-preserving mosaic, EMA weights, adaptive learning rate, model
  selection by validation AP@0.5.
- **Post-processing:** decode → confidence threshold → NMS that also merges
  boxes whose centres are closer than 0.05 of the image (side-by-side
  duplicates of small deer).

## Parameter Order Convention

All functions in this project follow a consistent argument order:

1. Data / content (`image`, `boxes`, `images_dir`, `labels_dir`)
2. Destination paths (`output_dir`)
3. Size parameters (`crop_size`, `image_size`, `max_size`)
4. Count parameters (`n_crops`, `n_holes`, `num_blocks`)
5. Thresholds / probabilities (`conf_threshold`, `iou_threshold`, `min_empty_fraction`)
6. Safety / mode flags last (`dry_run`, `seed`)

Docstrings follow the Google style (`Args:` / `Returns:`).

## SOLID Principles

| Principle | How |
|-----------|-----|
| Single Responsibility | Each file/class has exactly one job |
| Open/Closed | Hyperparameters in config/; swap backbone by subclassing |
| Liskov Substitution | Any `Backbone` subclass works in `DeerDetector` |
| Interface Segregation | `Backbone` abstract interface is minimal |
| Dependency Inversion | `Trainer`/`DeerDetector` depend on abstractions |
