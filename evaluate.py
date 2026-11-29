"""
evaluate.py
-----------
Run after training. Produces a results/ folder with annotated images,
a precision-recall curve, a confidence histogram, a 12-image summary
grid, and a metrics.txt summary.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best.pt --conf 0.3
"""

import argparse
import itertools
from pathlib import Path

import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config.config_loader import load_config
from data.class_policy import ClassPolicy
from data.dataset import DeerDataset
from data.transforms import ValTransform
from models.detector import build_detector
from models.target_builder import DEFAULT_ANCHORS
from training.metrics import (
    non_maximum_suppression, compute_average_precision, cxcywh_to_xyxy, compute_iou,
)


from data.splitter import extract_group_key
from models.decode import decode_predictions


def match_detections(pred_boxes, gt_boxes, iou_threshold):
    """
    Greedy TP/FP/FN counting for one image: each prediction (in given
    order) claims the unclaimed GT box it overlaps most, and counts as
    TP if that IoU clears the threshold. Single implementation shared
    by the fixed-threshold metrics, the threshold sweep, and the
    per-group breakdown -- these three used to be copy-pasted loops.
    """
    tp = fp = 0
    matched = set()
    for pb in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched:
                continue
            iou = compute_iou(pb.unsqueeze(0), gb.unsqueeze(0)).item()
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_threshold:
            tp += 1
            matched.add(best_j)
        else:
            fp += 1
    fn = gt_boxes.shape[0] - len(matched)
    return tp, fp, fn


def draw_boxes_on_axes(ax, image_tensor, pred_boxes, pred_scores, gt_boxes, title=""):
    """Show an image with ground truth (red) and predictions (green, with score).

    Args:
        ax (matplotlib.axes.Axes): Axes to draw on.
        image_tensor (torch.Tensor): Image of shape (C, H, W).
        pred_boxes (torch.Tensor): Predicted boxes (N, 4), normalised xyxy.
        pred_scores (torch.Tensor): Confidence per predicted box, shape (N,).
        gt_boxes (torch.Tensor): Ground-truth boxes (M, 4), normalised cxcywh.
        title (str): Axes title.
    """
    img = image_tensor.permute(1, 2, 0).cpu().numpy()
    H, W = img.shape[:2]
    ax.imshow(img, cmap="gray" if img.shape[2] == 1 else None)
    ax.set_title(title, fontsize=8)
    ax.axis("off")

    for box in gt_boxes:
        cx, cy, bw, bh = box.tolist()
        x1, y1 = (cx - bw/2) * W, (cy - bh/2) * H
        rect = mpatches.Rectangle((x1, y1), bw*W, bh*H, linewidth=1.5,
                                   edgecolor="red", facecolor="none")
        ax.add_patch(rect)

    for box, score in zip(pred_boxes.tolist(), pred_scores.tolist()):
        x1, y1, x2, y2 = box
        rect = mpatches.Rectangle((x1*W, y1*H), (x2-x1)*W, (y2-y1)*H, linewidth=1.5,
                                   edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.text(x1*W+2, y1*H+2, f"{score:.2f}", color="lime", fontsize=6, fontweight="bold")


def main():
    """Evaluate a checkpoint on the test or val split: AP, threshold sweep, per-group table, figures."""
    # Headless backend, selected HERE rather than at import time: this
    # module is imported by compare_predictions.py (for match_detections)
    # and hence by the comparison notebook, where a global switch to Agg
    # would silently disable inline figures.
    matplotlib.use("Agg")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="config/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--split",      default="test", choices=["test", "val"],
                        help="Which split to evaluate (default test). "
                             "Evaluating val with the same command makes "
                             "the val/test gap directly measurable, and "
                             "val is the honest place to pick a "
                             "deployment threshold.")
    parser.add_argument("--conf",       type=float, default=0.3,
                        help="Decode floor for detections (default 0.3). "
                             "Metrics are reported BOTH here and at the "
                             "best-F1 threshold found by the sweep.")
    parser.add_argument("--iou-nms",    type=float, default=0.30,
                        help="NMS IoU threshold (default 0.30)")
    parser.add_argument("--center-dist", type=float, default=0.05,
                        help="NMS center-distance threshold (default 0.05). "
                             "Boxes whose centres are closer than this are "
                             "merged even if IoU=0 -- essential for deer "
                             "smaller than one grid cell.")
    parser.add_argument("--output",     default="results")
    parser.add_argument("--dump-predictions", action="store_true",
                        help="Also write <output>/preds.json: per-image GT "
                             "and post-NMS detections in a model-agnostic "
                             "format, so this model and the Ultralytics "
                             "baselines can later be scored by one scorer "
                             "instead of comparing published metrics that "
                             "use different interpolation.")
    parser.add_argument("--model-name", default=None,
                        help="Label for the dump (default: checkpoint stem).")
    parser.add_argument("--no-annotated", action="store_true",
                        help="Skip the per-image annotated pictures (one PNG "
                             "per test image -- thousands on a large test "
                             "set). Plots, summary grid, metrics and the "
                             "prediction dump are still written.")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    # The forward pass runs on the GPU when one is visible (choose it with
    # CUDA_VISIBLE_DEVICES); decoding, NMS and scoring stay on the CPU, so
    # results are the same either way.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_annotated:
        (out_dir / "annotated").mkdir(exist_ok=True)

    model_cfg = cfg["model"]
    model = build_detector(model_cfg)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    # Decode with the anchors stored in the checkpoint (auto-anchors
    # change with the data); DEFAULT_ANCHORS only for old checkpoints
    # that predate anchor embedding. Same for the xy offset mapping:
    # the checkpoint knows whether it was trained with neighbour-cell
    # assignment, overriding whatever the current config says.
    anchors = ckpt.get("anchors", DEFAULT_ANCHORS)
    if "neighbor_cells" in ckpt:
        model.extended_offsets = bool(ckpt["neighbor_cells"])

    trained_epochs = ckpt.get("epoch", "?")
    best_val_loss  = ckpt.get("val_loss", float("nan"))
    print(f"Checkpoint: epoch {trained_epochs}, val_loss {best_val_loss:.4f}")

    grid_size = cfg["data"]["image_size"] // (2 ** model_cfg["backbone_blocks"])
    transform = ValTransform(image_size=cfg["data"]["image_size"])

    base = cfg["data"]["images_dir"].replace("/images", "").replace("\\images", "")
    class_policy = ClassPolicy.from_config(cfg)
    test_ds = DeerDataset(
        images_dir=f"{base}/{args.split}/images", labels_dir=f"{base}/{args.split}/labels",
        transform=transform, class_policy=class_policy,
    )
    print(f"Evaluating split: {args.split}  ({len(test_ds)} images)")

    all_pred_boxes, all_pred_scores, all_gt_boxes, all_group_keys = [], [], [], []
    _all_pred_w, _all_pred_h, _all_gt_w, _all_gt_h = [], [], [], []

    # Images are drawn AFTER the threshold sweep, so annotated outputs
    # show detections at the chosen operating threshold -- drawing at the
    # decode floor buried every image under ~150 low-score boxes once
    # focal loss reshaped the confidence distribution. Only names and GT
    # are kept; images are re-read from test_ds when drawn, because
    # holding every 624px tensor needs ~4.7 MB per image (~9 GB on a
    # 1,900-image test set).
    all_names, all_gt_cxcywh = [], []

    for i in range(len(test_ds)):
        sample = test_ds[i]
        img_tensor = sample["image"].unsqueeze(0)
        gt_boxes_cxcywh = sample["boxes"]

        with torch.no_grad():
            raw = model(img_tensor.to(device), apply_sigmoid=True)[0].cpu()

        boxes, scores = decode_predictions(raw, grid_size, anchors, args.conf)

        if boxes.shape[0] > 0:
            kept   = non_maximum_suppression(
                boxes, scores, args.iou_nms, args.center_dist
            )
            boxes  = boxes[kept]
            scores = scores[kept]

        gt_xyxy = (cxcywh_to_xyxy(gt_boxes_cxcywh) if gt_boxes_cxcywh.shape[0] > 0
                   else torch.zeros((0, 4)))

        all_pred_boxes.append(boxes)
        all_pred_scores.append(scores)
        all_gt_boxes.append(gt_xyxy)
        all_group_keys.append(extract_group_key(Path(sample["path"]).name))

        # --- Box size diagnostic accumulation --------------------------------
        if boxes.shape[0] > 0:
            pred_w = (boxes[:, 2] - boxes[:, 0]).tolist()
            pred_h = (boxes[:, 3] - boxes[:, 1]).tolist()
            _all_pred_w.extend(pred_w)
            _all_pred_h.extend(pred_h)
        if gt_boxes_cxcywh.shape[0] > 0:
            _all_gt_w.extend(gt_boxes_cxcywh[:, 2].tolist())
            _all_gt_h.extend(gt_boxes_cxcywh[:, 3].tolist())

        all_names.append(Path(sample["path"]).name)
        all_gt_cxcywh.append(gt_boxes_cxcywh)

    # ── Box size diagnostic ───────────────────────────────────────────────
    # This is the most important number for understanding whether the
    # box regression is working. Predicted boxes should be roughly the
    # same size as GT boxes. If pred >> GT, the model outputs large tw/th
    # values and the fix is to re-run k-means and update DEFAULT_ANCHORS.
    if _all_pred_w and _all_gt_w:
        mean_pred_w = np.mean(_all_pred_w)
        mean_pred_h = np.mean(_all_pred_h)
        mean_gt_w   = np.mean(_all_gt_w)
        mean_gt_h   = np.mean(_all_gt_h)
        size_ratio_w = mean_pred_w / mean_gt_w if mean_gt_w > 0 else float("inf")
        size_ratio_h = mean_pred_h / mean_gt_h if mean_gt_h > 0 else float("inf")
        print(f"\n--- Box size diagnostic ---")
        print(f"  Mean GT   size : {mean_gt_w:.4f} x {mean_gt_h:.4f}  (normalised)")
        print(f"  Mean pred size : {mean_pred_w:.4f} x {mean_pred_h:.4f}  (normalised)")
        print(f"  Ratio pred/GT  : {size_ratio_w:.2f}x wide, {size_ratio_h:.2f}x tall")
        if size_ratio_w > 2 or size_ratio_h > 2:
            print(f"  *** Predicted boxes are {max(size_ratio_w,size_ratio_h):.1f}x too large. ***")
            print(f"  Action: re-run notebooks/02_anchor_kmeans.ipynb on the CURRENT")
            print(f"  merged dataset (all images including recent additions) and paste")
            print(f"  the output into models/target_builder.py DEFAULT_ANCHORS.")
        elif size_ratio_w < 0.5 or size_ratio_h < 0.5:
            print(f"  *** Predicted boxes are {1/min(size_ratio_w,size_ratio_h):.1f}x too SMALL. ***")
            print(f"  The GT deer in this split are larger than the training-set")
            print(f"  average (e.g. a lower-altitude flight), and the model is")
            print(f"  predicting training-typical sizes. Undersized boxes cap IoU")
            print(f"  well below 0.5 even when perfectly centred -- this directly")
            print(f"  explains an AP@0.25 >> AP@0.50 gap on this split. Fixes are")
            print(f"  data-side: more size-diverse training data, and/or re-run")
            print(f"  anchor k-means on the merged dataset.")
        else:
            print(f"  Box sizes look reasonable (0.5x - 2x).")

    ap_50 = compute_average_precision(all_pred_boxes, all_pred_scores, all_gt_boxes, iou_threshold=0.5)
    ap_25 = compute_average_precision(all_pred_boxes, all_pred_scores, all_gt_boxes, iou_threshold=0.25)

    def counts_at_threshold(thresh):
        """Return total (TP, FP, FN) over the split at one confidence threshold, IoU 0.5."""
        c_tp = c_fp = c_fn = 0
        for pred_b, pred_s, gt_b in zip(all_pred_boxes, all_pred_scores, all_gt_boxes):
            i_tp, i_fp, i_fn = match_detections(pred_b[pred_s >= thresh], gt_b, 0.5)
            c_tp += i_tp; c_fp += i_fp; c_fn += i_fn
        return c_tp, c_fp, c_fn

    # ── Threshold sweep + best-F1 operating point ─────────────────────────
    # Focal loss shifted the confidence scale, so no fixed threshold is
    # meaningful across runs. Sweep from the decode floor up, report
    # metrics at the max-F1 point, and keep the fixed --conf numbers
    # for reference. (Picking the threshold on the same split it is
    # reported on flatters the numbers slightly -- for deployment, pick
    # it with --split val and then evaluate on test.)
    thresholds = np.linspace(args.conf, 0.95, 40)
    pr_precisions, pr_recalls, pr_f1s = [], [], []
    for thresh in thresholds:
        t_tp, t_fp, t_fn = counts_at_threshold(thresh)
        p = t_tp / (t_tp + t_fp + 1e-6)
        r = t_tp / (t_tp + t_fn + 1e-6)
        pr_precisions.append(p)
        pr_recalls.append(r)
        pr_f1s.append(2 * p * r / (p + r + 1e-6))

    best_idx  = int(np.argmax(pr_f1s))
    best_conf = float(thresholds[best_idx])
    b_tp, b_fp, b_fn = counts_at_threshold(best_conf)
    b_precision = b_tp / (b_tp + b_fp + 1e-6)
    b_recall    = b_tp / (b_tp + b_fn + 1e-6)
    b_f1        = pr_f1s[best_idx]

    tp, fp, fn = counts_at_threshold(args.conf)
    precision = tp / (tp + fp + 1e-6)
    recall    = tp / (tp + fn + 1e-6)
    f1        = 2 * precision * recall / (precision + recall + 1e-6)

    # ── Per-group breakdown at the best-F1 threshold ──────────────────────
    # Shows WHICH source videos/sequences drive the misses. A large
    # val/test gap usually means one or two groups the model has never
    # seen anything like -- this table makes that visible instead of
    # leaving it a single averaged number.
    group_stats = {}
    for key, pred_b, pred_s, gt_b in zip(all_group_keys, all_pred_boxes, all_pred_scores, all_gt_boxes):
        g_tp, g_fp, g_fn = match_detections(pred_b[pred_s >= best_conf], gt_b, 0.5)
        stats = group_stats.setdefault(key, {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0})
        stats["images"] += 1
        stats["gt"] += gt_b.shape[0]
        stats["tp"] += g_tp; stats["fp"] += g_fp; stats["fn"] += g_fn

    group_lines = [f"{'group':<40} {'imgs':>4} {'GT':>4} {'TP':>4} {'FN':>4} {'FP':>4}"]
    for key in sorted(group_stats, key=lambda k: -group_stats[k]["fn"]):
        s = group_stats[key]
        group_lines.append(f"{key[:40]:<40} {s['images']:>4} {s['gt']:>4} "
                           f"{s['tp']:>4} {s['fn']:>4} {s['fp']:>4}")
    group_table = "\n".join(group_lines)

    metrics_text = f"""Deer Detector -- Evaluation Results
====================================
Checkpoint : {args.checkpoint}
Epochs     : {trained_epochs}
Val loss   : {best_val_loss:.4f}
Split      : {args.split}  ({len(test_ds)} images)
Decode conf: {args.conf}

--- Best operating point (max F1 over threshold sweep, IoU = 0.5) ---
Conf thresh : {best_conf:.3f}
True  Positives : {b_tp}
False Positives : {b_fp}
False Negatives : {b_fn}
Precision : {b_precision:.3f}  ({b_precision*100:.1f}%)
Recall    : {b_recall:.3f}  ({b_recall*100:.1f}%)
F1 Score  : {b_f1:.3f}

--- Metrics at the fixed decode threshold (conf = {args.conf}) ---
TP {tp} / FP {fp} / FN {fn}
Precision : {precision:.3f}   Recall : {recall:.3f}   F1 : {f1:.3f}

--- Threshold-independent (headline numbers for comparing runs) ---
AP@0.25   : {ap_25:.3f}
AP@0.50   : {ap_50:.3f}   -- main metric

--- Per-group breakdown at conf = {best_conf:.3f} (sorted by misses) ---
{group_table}

--- What these mean ---
Precision: of all boxes the model drew at conf>={best_conf:.2f}, {b_precision*100:.0f}% actually had a deer.
Recall:    of all real deer in the {args.split} set, the model found {b_recall*100:.0f}%.
AP@0.50:   area under precision-recall curve at IoU>=0.5 (1.0 = perfect),
           independent of any threshold choice -- compare runs with this.

For wildlife rescue, RECALL matters most: missing a fawn is worse
than a false alarm. Target recall > 0.80 before deployment.
"""
    (out_dir / "metrics.txt").write_text(metrics_text, encoding="utf-8")
    print(metrics_text)

    # ── Model-agnostic prediction dump ────────────────────────────────────
    # One file per model in a shared format, so several models -- these
    # seeds, and the Ultralytics baselines trained elsewhere -- can later
    # be scored by ONE scorer. Comparing published metrics instead would
    # compare interpolation conventions as much as models.
    # Detections are post-NMS and above the decode floor, NOT filtered to
    # an operating point: the consumer must be able to sweep thresholds.
    if args.dump_predictions:
        import json

        def clamped(box):
            """Corners clipped to [0, 1] for the dump only.

            GT reaches here through cxcywh_to_xyxy, which does no
            clipping, so a box annotated flush against the frame edge
            lands ~1e-6 outside after the cx +- w/2 arithmetic -- float
            noise, not annotation (about 0.001 px at 1024). Predictions
            are already clipped in models/decode.py, so without this the
            dump would state a [0,1] contract while GT quietly violated
            it, and a strict consumer would reject the file.

            Deliberately NOT applied inside cxcywh_to_xyxy: that
            function feeds the metric path, and every number this
            project has reported was computed without it. A 1e-6 corner
            shift cannot move an IoU across the 0.5 threshold, so
            leaving the metric path untouched costs nothing and keeps
            past results exactly reproducible.
            """
            return [round(min(max(v, 0.0), 1.0), 6) for v in box]

        payload = {
            "model": args.model_name or Path(args.checkpoint).stem,
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "conf_floor": args.conf,
            "nms": {"iou_threshold": args.iou_nms,
                    "center_dist_threshold": args.center_dist},
            "box_format": "xyxy normalised [0,1]",
            "images": [
                {
                    "name": name,
                    "group": group,
                    "gt": [clamped(b) for b in gt.tolist()],
                    "pred": [clamped(b) + [round(float(s), 6)]
                             for b, s in zip(pred_b.tolist(), pred_s.tolist())],
                }
                for name, group, gt, pred_b, pred_s in zip(
                    all_names, all_group_keys, all_gt_boxes,
                    all_pred_boxes, all_pred_scores)
            ],
        }
        dump_path = out_dir / "preds.json"
        dump_path.write_text(json.dumps(payload), encoding="utf-8")
        n_pred = sum(len(i["pred"]) for i in payload["images"])
        print(f"Wrote {dump_path} ({len(payload['images'])} images, "
              f"{n_pred} detections, {dump_path.stat().st_size / 1024**2:.1f} MB)")

    # ── Annotated images, drawn at the operating threshold ────────────────
    all_deer_samples = []
    for i in range(len(all_names)):
        disp_mask = all_pred_scores[i] >= best_conf
        boxes_disp, scores_disp = all_pred_boxes[i][disp_mask], all_pred_scores[i][disp_mask]
        n_det, n_gt = boxes_disp.shape[0], all_gt_cxcywh[i].shape[0]

        if not args.no_annotated:
            fig, ax = plt.subplots(figsize=(4, 4))
            draw_boxes_on_axes(ax, test_ds[i]["image"], boxes_disp, scores_disp, all_gt_cxcywh[i],
                               title=f"{all_names[i]}\n{n_det} pred / {n_gt} GT @ conf>={best_conf:.2f}")
            fig.savefig(out_dir / "annotated" / all_names[i], bbox_inches="tight", dpi=100)
            plt.close(fig)

        if n_gt > 0:
            # The dataset index, not the image: the grid re-reads its 12.
            all_deer_samples.append(
                (all_group_keys[i], i, boxes_disp, scores_disp,
                 all_gt_cxcywh[i], all_names[i])
            )

    # ── Pick a DIVERSE subset for the summary grid ────────────────────────
    # Round-robin across distinct groups (source videos/sequences) so the
    # 12-image grid represents different environments, not 12 consecutive
    # frames of one flight. See data/splitter.py's extract_group_key
    # docstring for what counts as a "group".
    by_group: dict[str, list] = {}
    for entry in all_deer_samples:
        by_group.setdefault(entry[0], []).append(entry)

    n_groups = len(by_group)
    print(f"{args.split} set deer-containing images span {n_groups} distinct source group(s).")
    if n_groups == 1:
        print("  NOTE: all deer-containing images come from a single source "
              "sequence -- the summary grid below will necessarily show one "
              "environment. Consider adding deer-containing data from more "
              "sources for a more representative sample.")

    # Round-robin: take one from each group in turn, cycling through
    # groups repeatedly until 12 samples are collected or all groups
    # are exhausted. itertools.zip_longest interleaves the per-group
    # lists; None marks a group that ran out early.
    interleaved = itertools.chain.from_iterable(
        itertools.zip_longest(*by_group.values())
    )
    grid_samples = []
    for entry in interleaved:
        if entry is None:
            continue
        grid_samples.append(entry[1:])  # drop the group_key, keep the rest
        if len(grid_samples) >= 12:
            break

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(pr_recalls, pr_precisions, "b-o", markersize=3, linewidth=2)
    ax.fill_between(pr_recalls, pr_precisions, alpha=0.15, color="blue")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curve, {args.split} set  (AP@0.5 = {ap_50:.3f})", fontsize=13)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.scatter([b_recall], [b_precision], color="red", zorder=5, s=90,
               label=f"Operating point conf={best_conf:.2f}: P={b_precision:.2f}, R={b_recall:.2f}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.savefig(out_dir / "precision_recall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir}/precision_recall.png")

    all_scores_flat = (torch.cat([s for s in all_pred_scores if s.shape[0] > 0])
                        if any(s.shape[0] > 0 for s in all_pred_scores) else torch.tensor([]))

    fig, ax = plt.subplots(figsize=(7, 4))
    if all_scores_flat.shape[0] > 0:
        ax.hist(all_scores_flat.numpy(), bins=30, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.axvline(x=args.conf, color="grey", linestyle=":", label=f"Decode floor = {args.conf}")
    ax.axvline(x=best_conf, color="red", linestyle="--", label=f"Operating threshold = {best_conf:.2f}")
    ax.set_xlabel("Confidence Score", fontsize=12)
    ax.set_ylabel("Number of Detections", fontsize=12)
    ax.set_title("Distribution of Predicted Confidence Scores", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    fig.savefig(out_dir / "confidence_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir}/confidence_hist.png")

    if grid_samples:
        n = len(grid_samples)
        ncols = 4
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*3.5, nrows*3.5))
        axes = np.array(axes).flatten()

        for ax, (idx, pb, ps, gtb, name) in zip(axes, grid_samples):
            draw_boxes_on_axes(ax, test_ds[idx]["image"], pb, ps, gtb, title=name)
        for ax in axes[len(grid_samples):]:
            ax.axis("off")

        green_patch = mpatches.Patch(color="lime", label="Prediction")
        red_patch   = mpatches.Patch(color="red",  label="Ground Truth")
        fig.legend(handles=[green_patch, red_patch], loc="lower center", ncol=2,
                   fontsize=11, bbox_to_anchor=(0.5, -0.02))

        fig.suptitle(
            f"Deer Detector -- {args.split} Set Results (conf>={best_conf:.2f})\n"
            f"AP@0.5 = {ap_50:.3f}   Precision = {b_precision:.2f}   Recall = {b_recall:.2f}",
            fontsize=13, y=1.01,
        )
        fig.tight_layout()
        fig.savefig(out_dir / "summary_grid.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_dir}/summary_grid.png")

    print(f"\nAll results in: {out_dir}/")
    print("Files to show your teacher:")
    print(f"  {out_dir}/summary_grid.png       -- 12 annotated test images")
    print(f"  {out_dir}/precision_recall.png   -- PR curve")
    print(f"  {out_dir}/confidence_hist.png    -- score distribution")
    print(f"  {out_dir}/metrics.txt            -- numbers summary")


if __name__ == "__main__":
    main()
