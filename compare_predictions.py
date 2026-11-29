"""
compare_predictions.py
----------------------
Score several models' prediction dumps with ONE scorer.

Published metrics from two evaluators compare interpolation conventions
as much as they compare models -- Ultralytics' mAP50 and this project's
AP@0.5 both integrate a PR curve at IoU 0.5, but not the same way. So
every model dumps raw per-image predictions (evaluate.py
--dump-predictions, and the same JSON shape from the Ultralytics side)
and this script applies one matcher, one threshold sweep and one
grouping to all of them.

Dumps may declare different confidence floors. Everything is scored at
the HIGHEST floor present, because a model dumped at 0.3 has no
recoverable detections below it -- scoring others lower would credit
them for a part of the PR curve their competitor was never allowed to
show.

Usage:
    python compare_predictions.py ../predictions
    python compare_predictions.py ../predictions --per-group
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate import match_detections          # one matcher, shared
from training.metrics import compute_average_precision

IOU = 0.5


def load_dumps(root: Path) -> list[dict]:
    """Load every prediction dump below a folder.

    Args:
        root (Path): Folder searched recursively for *.json files.

    Returns:
        list[dict]: The dumps, sorted by path; JSON files without an
        "images" key (other result files) are skipped.
    """
    files = sorted(root.rglob("*.json"))
    dumps = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "images" not in data:
            continue
        dumps.append(data)
    return dumps


def iou_matrix(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    (P, G) IoU between two sets of xyxy boxes, vectorised.

    Same definition as training.metrics.compute_iou -- equivalence is
    asserted in tests/test_compare_predictions.py, so the speed-up
    cannot silently become a second, divergent metric. Needed because a
    focal-loss model dumped at a 0.05 floor carries ~60k detections,
    and recomputing IoU once per swept threshold would make scoring
    take minutes per model.
    """
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=np.float32)
    x1 = np.maximum(pred[:, None, 0], gt[None, :, 0])
    y1 = np.maximum(pred[:, None, 1], gt[None, :, 1])
    x2 = np.minimum(pred[:, None, 2], gt[None, :, 2])
    y2 = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_p = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_g = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    return inter / (area_p[:, None] + area_g[None, :] - inter + 1e-6)


def match_from_matrix(mat: np.ndarray, keep: np.ndarray, iou_thr: float):
    """
    Greedy TP/FP/FN from a precomputed IoU matrix.

    Identical rule to evaluate.match_detections: predictions are walked
    in ARRAY order (not score order -- that is what the existing
    numbers were computed with), each claims the unclaimed GT it
    overlaps most, and counts as TP only if that IoU clears the
    threshold.
    """
    n_gt = mat.shape[1]
    matched, tp, fp = set(), 0, 0
    for pi in keep:
        best_iou, best_j = 0.0, -1
        for gj in range(n_gt):
            if gj in matched:
                continue
            if mat[pi, gj] > best_iou:
                best_iou, best_j = mat[pi, gj], gj
        if best_iou >= iou_thr:
            tp += 1
            matched.add(best_j)
        else:
            fp += 1
    return tp, fp, n_gt - len(matched)


def score(dump: dict, floor: float, thresholds) -> dict:
    """AP plus the max-F1 operating point, for one model."""
    pred_boxes, pred_scores, gt_boxes, groups = [], [], [], []
    mats, arrs = [], []
    for img in dump["images"]:
        keep = [p for p in img["pred"] if p[4] >= floor]
        pb = np.array([p[:4] for p in keep], dtype=np.float32).reshape(-1, 4)
        ps = np.array([p[4] for p in keep], dtype=np.float32)
        gt = np.array(img["gt"], dtype=np.float32).reshape(-1, 4)
        mats.append(iou_matrix(pb, gt))
        arrs.append(ps)
        pred_boxes.append(torch.from_numpy(pb))
        pred_scores.append(torch.from_numpy(ps))
        gt_boxes.append(torch.from_numpy(gt))
        groups.append(img["group"])

    ap50 = compute_average_precision(pred_boxes, pred_scores, gt_boxes, IOU)
    ap25 = compute_average_precision(pred_boxes, pred_scores, gt_boxes, 0.25)

    sweep = []
    best = {"f1": -1.0}
    for thresh in thresholds:
        tp = fp = fn = 0
        for mat, ps in zip(mats, arrs):
            i_tp, i_fp, i_fn = match_from_matrix(
                mat, np.nonzero(ps >= thresh)[0], IOU)
            tp += i_tp; fp += i_fp; fn += i_fn
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        sweep.append({"conf": float(thresh), "precision": precision,
                      "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn})
        if f1 > best["f1"]:
            best = {"f1": f1, "conf": float(thresh), "tp": tp, "fp": fp,
                    "fn": fn, "precision": precision, "recall": recall}

    return {"model": dump["model"], "family": family(dump["model"]),
            "ap50": ap50, "ap25": ap25, "sweep": sweep,
            "n_pred": sum(len(p) for p in pred_boxes), **best,
            "_arrays": (mats, arrs, gt_boxes, groups)}


def family(model_name: str) -> str:
    """Strip a trailing seed so runs of one config group together."""
    return model_name.rsplit("-seed", 1)[0] if "-seed" in model_name else model_name


def per_group(result: dict, conf: float | None = None) -> dict:
    """TP/FP/FN per source group at an operating threshold."""
    mats, scores, gt_boxes, groups = result["_arrays"]
    conf = result["conf"] if conf is None else conf
    table = defaultdict(lambda: {"imgs": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0})
    for mat, ps, gt, key in zip(mats, scores, gt_boxes, groups):
        tp, fp, fn = match_from_matrix(mat, np.nonzero(ps >= conf)[0], IOU)
        row = table[key]
        row["imgs"] += 1; row["gt"] += gt.shape[0]
        row["tp"] += tp; row["fp"] += fp; row["fn"] += fn
    return dict(table)


def main() -> None:
    """Score all prediction dumps in a folder with one matcher and print the tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="Folder containing prediction JSONs "
                                     "(searched recursively).")
    parser.add_argument("--per-group", action="store_true",
                        help="Also print a per-group table per family.")
    args = parser.parse_args()

    dumps = load_dumps(Path(args.root))
    if not dumps:
        raise SystemExit(f"No prediction dumps found under {args.root}")

    floor = max(d.get("conf_floor", 0.0) for d in dumps)
    floors = {d["model"]: d.get("conf_floor") for d in dumps}
    n_images = {len(d["images"]) for d in dumps}
    n_gt = {sum(len(i["gt"]) for i in d["images"]) for d in dumps}

    print(f"{len(dumps)} dumps | images {n_images} | GT boxes {n_gt}")
    if len(n_images) > 1 or len(n_gt) > 1:
        print("  WARNING: dumps disagree on the split -- results are NOT comparable.")
    print(f"Common confidence floor: {floor} "
          f"(declared: {sorted(set(floors.values()))})\n")

    thresholds = np.linspace(floor, 0.95, 40)
    results = [score(d, floor, thresholds) for d in dumps]
    results.sort(key=lambda r: (-r["ap50"]))

    print(f"{'model':<28} {'AP@0.50':>8} {'AP@0.25':>8} {'conf':>6} "
          f"{'P':>6} {'R':>6} {'F1':>6} {'TP':>5} {'FP':>6} {'FN':>5}")
    print("-" * 92)
    for r in results:
        print(f"{r['model']:<28} {r['ap50']:>8.3f} {r['ap25']:>8.3f} "
              f"{r['conf']:>6.2f} {r['precision']:>6.3f} {r['recall']:>6.3f} "
              f"{r['f1']:>6.3f} {r['tp']:>5} {r['fp']:>6} {r['fn']:>5}")

    print(f"\n{'family':<28} {'n':>2} {'AP@0.50 mean+-std':>20} {'range':>16} "
          f"{'AP@0.25':>9} {'P':>6} {'R':>6}")
    print("-" * 92)
    fams = defaultdict(list)
    for r in results:
        fams[family(r["model"])].append(r)
    for name, group in sorted(fams.items(), key=lambda kv: -statistics.mean(
            r["ap50"] for r in kv[1])):
        aps = [r["ap50"] for r in group]
        sd = statistics.stdev(aps) if len(aps) > 1 else 0.0
        print(f"{name:<28} {len(group):>2} "
              f"{statistics.mean(aps):>12.3f} +- {sd:<5.3f} "
              f"{min(aps):>7.3f}-{max(aps):<7.3f} "
              f"{statistics.mean(r['ap25'] for r in group):>9.3f} "
              f"{statistics.mean(r['precision'] for r in group):>6.3f} "
              f"{statistics.mean(r['recall'] for r in group):>6.3f}")

    if args.per_group:
        for name, group in sorted(fams.items()):
            best_run = max(group, key=lambda r: r["ap50"])
            print(f"\n--- per-group, {best_run['model']} "
                  f"(best of {len(group)}) at conf {best_run['conf']:.2f} ---")
            table = per_group(best_run)
            print(f"{'group':<44} {'imgs':>4} {'GT':>4} {'TP':>4} {'FN':>4} {'FP':>5}")
            for key in sorted(table, key=lambda k: -table[k]["fn"])[:12]:
                row = table[key]
                print(f"{key[:44]:<44} {row['imgs']:>4} {row['gt']:>4} "
                      f"{row['tp']:>4} {row['fn']:>4} {row['fp']:>5}")


if __name__ == "__main__":
    main()
