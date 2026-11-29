"""
training/trainer.py
-------------------
Single Responsibility: run training and validation epochs.

Per-epoch validation now includes real detection metrics (precision,
recall, AP@0.5) on top of loss, and everything is written to a
crash-resilient history.json after every epoch -- so if a long run
gets killed partway through (power loss, OOM, manual abort), you keep
the full epoch-by-epoch record up to the last completed epoch.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from models.decode import decode_predictions
from models.ema import ModelEMA
from models.loss import DetectionLoss
from models.target_builder import build_targets, DEFAULT_ANCHORS
from training.metrics import (
    non_maximum_suppression,
    compute_average_precision,
    compute_iou,
    cxcywh_to_xyxy,
)


class Trainer:
    """Encapsulates the full training loop."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
        grid_size: int,
        anchors: torch.Tensor = None,
        neighbor_cells: bool = False,
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.device       = device
        self.grid_size    = grid_size
        # Anchors are injected (auto-computed from the train split or
        # DEFAULT_ANCHORS) and stored in every checkpoint, so decoding
        # at evaluation time always matches what training used.
        self.anchors      = anchors if anchors is not None else DEFAULT_ANCHORS
        # Neighbour-cell assignment (must match the model's
        # extended_offsets flag; build_detector sets both from the
        # same config key). Stored in checkpoints alongside anchors.
        self.neighbor_cells = neighbor_cells
        # Cap on decoded detections per image (top-K by score) before
        # NMS in the per-epoch val metrics. Focal-loss models emit
        # thousands of low-score boxes above the 0.3 floor, and the
        # O(K^2) NMS on them made val metrics as slow as training.
        self.val_max_detections = cfg.get("val_max_detections", 300)
        # Weight EMA: validated and checkpointed instead of the live
        # weights, so both the reported metrics and the saved model
        # come from the averaged (less noisy) copy. Off by default.
        self.ema = (ModelEMA(self.model,
                             decay=cfg.get("ema_decay", 0.999),
                             warmup=cfg.get("ema_warmup", 500))
                    if cfg.get("use_ema", False) else None)
        self.eval_model = self.ema.module if self.ema else self.model
        if self.ema:
            print(f"Weight EMA: on (decay={self.ema.decay}, "
                  f"warmup={self.ema.warmup} steps)")

        # "both" (default) | "ap" | "loss" -- see run() for the rationale.
        self.early_stop_metric = cfg.get("early_stop_metric", "both")
        if self.early_stop_metric not in ("both", "ap", "loss"):
            raise ValueError(f"early_stop_metric must be 'both', 'ap', or "
                             f"'loss', got {self.early_stop_metric!r}")

        # How often to compute full detection metrics on the val set.
        # Decoding predictions is a Python-loop operation (slow-ish),
        # so this is configurable -- default every epoch, but you can
        # set val_metrics_every_n_epochs: 5 in the config if it's
        # adding too much overhead to a long run.
        self.val_metrics_every_n_epochs = cfg.get("val_metrics_every_n_epochs", 1)

        # Focal/GIoU options default to off so configs without the new
        # keys keep the original plain-BCE + smooth-L1 behaviour.
        self.criterion = DetectionLoss(
            lambda_coord=cfg["lambda_coord"],
            lambda_noobj=cfg["lambda_noobj"],
            use_focal_loss=cfg.get("use_focal_loss", False),
            focal_alpha=cfg.get("focal_alpha", 0.25),
            focal_gamma=cfg.get("focal_gamma", 2.0),
            use_giou_loss=cfg.get("use_giou_loss", False),
            anchors=self.anchors,
            xy_extended=neighbor_cells,
        )

        self.optimizer = Adam(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )

        # verbose= removed in PyTorch >= 2.2; LR reductions are logged manually below
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", patience=5, factor=0.5,
        )

        log_dir = Path(cfg["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt_dir = Path(cfg["checkpoint_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Archive the previous run BEFORE the SummaryWriter opens a new
        # event file in log_dir, so the archive gets a clean snapshot.
        self._archive_previous_run(log_dir)

        self.writer = SummaryWriter(log_dir=str(log_dir))

        # Crash-resilient per-epoch history, rewritten after every epoch.
        self.history_path = log_dir / "history.json"
        self.history = {
            "epoch": [], "train_loss": [], "val_loss": [],
            "val_precision": [], "val_recall": [], "val_ap50": [],
            "lr": [],
        }

        self.best_val_loss = float("inf")
        self.best_val_ap = float("-inf")
        self.epochs_no_improve = 0

    def _archive_previous_run(self, log_dir: Path) -> None:
        """
        Move the previous run's checkpoints, history.json, and
        TensorBoard event files into checkpoints/previous_runs/<stamp>/
        instead of silently overwriting them. Starting a new training
        used to destroy the previous best.pt -- which made the July
        GIoU-ablation results uninterpretable, because both "before"
        and "after" evaluations unknowingly used the NEW run's
        checkpoint. Nothing is deleted; stale runs can be pruned by
        hand from previous_runs/.
        """
        old_ckpts = sorted(self.ckpt_dir.glob("*.pt"))
        old_logs = [p for p in (log_dir / "history.json",
                                log_dir / "config_snapshot.yaml") if p.exists()]
        old_logs += sorted(log_dir.glob("events.out.tfevents*"))
        if not old_ckpts and not old_logs:
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive = self.ckpt_dir / "previous_runs" / stamp
        archive.mkdir(parents=True, exist_ok=True)
        for path in old_ckpts + old_logs:
            shutil.move(str(path), str(archive / path.name))
        print(f"Archived previous run ({len(old_ckpts)} checkpoints, "
              f"{len(old_logs)} log files) -> {archive}")

    def patience_decision(self, loss_improved: bool, ap_improved: bool,
                          has_metrics: bool) -> tuple[bool, bool]:
        """
        Decide, for one epoch, whether it counts toward early-stopping
        patience and whether it reset it. Returns (counts, improved).

        early_stop_metric:
          "both" -- reset when EITHER improves (default). Safe, but when
                    loss and AP are decoupled -- as they are on this
                    data, loss still falling at epoch 100 while AP
                    peaked at 20-40 -- patience never fires and most of
                    a run is wasted.
          "ap"   -- reset only on AP gains; the right policy here.
                    Epochs where metrics were not computed cannot count
                    toward patience (they carry no AP evidence).
          "loss" -- classic loss-only patience.
        """
        if self.early_stop_metric == "ap":
            return has_metrics, ap_improved
        if self.early_stop_metric == "loss":
            return True, loss_improved
        return True, (loss_improved or ap_improved)

    def run(self) -> None:
        """Train for up to `epochs` epochs.

        Each epoch trains, validates, computes val precision/recall/AP@0.5
        (every `val_metrics_every_n_epochs`), logs to TensorBoard and history.json, saves best.pt (lowest val
        loss) and best_ap.pt (highest val AP@0.5), and stops early when
        `patience` epochs pass without improvement under `early_stop_metric`.
        """
        for epoch in range(1, self.cfg["epochs"] + 1):
            print(f"\nEpoch {epoch}/{self.cfg['epochs']}")

            train_loss = self._train_one_epoch(epoch)
            val_loss   = self._validate_one_epoch(epoch)

            # Logged as two separate tags in the SAME log directory
            # (Loss/train, Loss/val) rather than add_scalars("Loss", {...}),
            # which would silently split each sub-tag into its own
            # subdirectory. Slash-namespaced tags render together in
            # TensorBoard without that fragmentation.
            self.writer.add_scalar("Loss/train", train_loss, epoch)
            self.writer.add_scalar("Loss/val", val_loss, epoch)

            current_lr = self.optimizer.param_groups[0]["lr"]
            self.writer.add_scalar("LR", current_lr, epoch)
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]["lr"]
            if new_lr < current_lr:
                print(f"  LR reduced: {current_lr:.6f} -> {new_lr:.6f}")

            # Real detection metrics, not just loss -- this is what
            # actually tells you if the model is learning to localise
            # deer, since loss can improve while detections stay useless.
            val_metrics = None
            if epoch % self.val_metrics_every_n_epochs == 0 or epoch == 1:
                val_metrics = self._compute_val_metrics()
                self.writer.add_scalar("Val/Precision", val_metrics["precision"], epoch)
                self.writer.add_scalar("Val/Recall", val_metrics["recall"], epoch)
                self.writer.add_scalar("Val/AP50", val_metrics["ap50"], epoch)
                print(f"  Val   metrics: Precision={val_metrics['precision']:.3f}  "
                      f"Recall={val_metrics['recall']:.3f}  AP@0.5={val_metrics['ap50']:.3f}")

            self._update_history(epoch, train_loss, val_loss, current_lr, val_metrics)

            # Two best-checkpoint criteria, always tracked independently:
            #   best.pt    -- lowest val LOSS (the historical criterion)
            #   best_ap.pt -- highest val AP@0.5 (what evaluation
            #                 actually measures)
            # They diverge: the GIoU run had min loss at epoch 54 and
            # peak AP at 45; the 7-seed server sweep had AP peaking at
            # epochs 16-40 while loss kept falling to 66-102.
            loss_improved = val_loss < self.best_val_loss
            if loss_improved:
                self.best_val_loss = val_loss
                self._save_checkpoint("best.pt", epoch, val_loss)
                print(f"  New best val loss: {val_loss:.4f} -- saved best.pt")

            ap_improved = (val_metrics is not None
                           and val_metrics["ap50"] > self.best_val_ap)
            if ap_improved:
                self.best_val_ap = val_metrics["ap50"]
                self._save_checkpoint("best_ap.pt", epoch, val_loss)
                print(f"  New best val AP@0.5: {self.best_val_ap:.3f} -- saved best_ap.pt")

            counts, improved = self.patience_decision(
                loss_improved, ap_improved, val_metrics is not None
            )
            if improved:
                self.epochs_no_improve = 0
            elif counts:
                self.epochs_no_improve += 1

            if epoch % 5 == 0:
                self._save_checkpoint(f"epoch_{epoch:03d}.pt", epoch, val_loss)

            if self.epochs_no_improve >= self.cfg["patience"]:
                print(f"  Early stopping: no improvement for {self.cfg['patience']} epochs.")
                break

        self.writer.close()
        print("\nTraining complete.")

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["images"].to(self.device)
            boxes  = batch["boxes"]

            predictions = self.model(images)

            targets, obj_mask, noobj_mask = build_targets(
                boxes_batch=boxes, grid_size=self.grid_size, anchors=self.anchors,
                neighbor_cells=self.neighbor_cells,
            )
            targets, obj_mask, noobj_mask = (
                targets.to(self.device), obj_mask.to(self.device), noobj_mask.to(self.device)
            )

            loss, components = self.criterion(predictions, targets, obj_mask, noobj_mask)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()
            if self.ema is not None:
                self.ema.update(self.model)

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                step = (epoch - 1) * len(self.train_loader) + batch_idx
                self.writer.add_scalar("Train/BatchLoss", loss.item(), step)
                self.writer.add_scalars("Train/Components", components, step)

        avg_loss = total_loss / len(self.train_loader)
        print(f"  Train loss: {avg_loss:.4f}")
        return avg_loss

    @torch.no_grad()
    def _validate_one_epoch(self, epoch: int) -> float:
        # eval_model is the EMA copy when EMA is enabled, else the live
        # model -- validation must score whatever gets checkpointed.
        self.eval_model.eval()
        total_loss = 0.0

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            boxes  = batch["boxes"]

            predictions = self.eval_model(images)

            targets, obj_mask, noobj_mask = build_targets(
                boxes_batch=boxes, grid_size=self.grid_size, anchors=self.anchors,
                neighbor_cells=self.neighbor_cells,
            )
            targets, obj_mask, noobj_mask = (
                targets.to(self.device), obj_mask.to(self.device), noobj_mask.to(self.device)
            )

            loss, _ = self.criterion(predictions, targets, obj_mask, noobj_mask)
            total_loss += loss.item()

        avg_loss = total_loss / len(self.val_loader)
        print(f"  Val   loss: {avg_loss:.4f}")
        return avg_loss

    @torch.no_grad()
    def _compute_val_metrics(
        self,
        conf_threshold: float = 0.3,
        iou_nms: float = 0.30,
        iou_metric: float = 0.5,
    ) -> dict:
        """
        Run one decode-and-match pass over the validation set to get
        real detection-level precision, recall, and AP@0.5 -- not just
        the loss number, which can look fine while detections stay
        useless (exactly the gap that made last week's numbers
        confusing: low loss didn't mean the boxes were any good).
        """
        self.eval_model.eval()
        all_pred_boxes, all_pred_scores, all_gt_boxes = [], [], []

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            boxes_batch = batch["boxes"]

            raw_batch = self.eval_model(images, apply_sigmoid=True)

            for i in range(images.shape[0]):
                boxes, scores = decode_predictions(
                    raw_batch[i].cpu(), self.grid_size, self.anchors, conf_threshold
                )
                if boxes.shape[0] > self.val_max_detections:
                    top = torch.topk(scores, self.val_max_detections).indices
                    boxes, scores = boxes[top], scores[top]
                if boxes.shape[0] > 0:
                    kept = non_maximum_suppression(boxes, scores, iou_nms, center_dist_threshold=0.05)
                    boxes, scores = boxes[kept], scores[kept]

                gt_cxcywh = boxes_batch[i]
                gt_xyxy = (cxcywh_to_xyxy(gt_cxcywh) if gt_cxcywh.shape[0] > 0
                           else torch.zeros((0, 4)))

                all_pred_boxes.append(boxes)
                all_pred_scores.append(scores)
                all_gt_boxes.append(gt_xyxy)

        ap50 = compute_average_precision(
            all_pred_boxes, all_pred_scores, all_gt_boxes, iou_threshold=iou_metric
        )

        tp = fp = fn = 0
        for pred_b, gt_b in zip(all_pred_boxes, all_gt_boxes):
            matched = set()
            for pb in pred_b:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_b):
                    if j in matched:
                        continue
                    iou = compute_iou(pb.unsqueeze(0), gb.unsqueeze(0)).item()
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= iou_metric:
                    tp += 1
                    matched.add(best_j)
                else:
                    fp += 1
            fn += gt_b.shape[0] - len(matched)

        precision = tp / (tp + fp + 1e-6)
        recall    = tp / (tp + fn + 1e-6)

        return {"precision": precision, "recall": recall, "ap50": ap50}

    def _update_history(self, epoch, train_loss, val_loss, lr, val_metrics):
        """Append this epoch's numbers and rewrite history.json immediately."""
        self.history["epoch"].append(epoch)
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["lr"].append(lr)
        self.history["val_precision"].append(val_metrics["precision"] if val_metrics else None)
        self.history["val_recall"].append(val_metrics["recall"] if val_metrics else None)
        self.history["val_ap50"].append(val_metrics["ap50"] if val_metrics else None)

        # Overwritten every epoch -- if training is killed mid-run, the
        # file on disk still reflects every epoch that completed.
        self.history_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")

    def _save_checkpoint(self, filename: str, epoch: int, val_loss: float) -> None:
        path = self.ckpt_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "val_loss": val_loss,
                # The EMA copy when enabled -- the checkpoint holds the
                # weights that were actually validated and would be
                # deployed, so evaluate.py needs no EMA awareness.
                "model_state": self.eval_model.state_dict(),
                "optim_state": self.optimizer.state_dict(),
                "ema": self.ema is not None,
                # Decoding at evaluation time must use the anchors the
                # model was trained against -- especially with
                # auto-anchors, which change whenever the data does.
                "anchors": self.anchors,
                # Same for the xy offset mapping: neighbour-cell models
                # decode xy as 2*sigmoid - 0.5.
                "neighbor_cells": self.neighbor_cells,
            },
            path,
        )
