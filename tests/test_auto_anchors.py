"""
tests/test_auto_anchors.py
--------------------------
Verify the train-split anchor k-means: recovers cluster structure,
sorts by area, and falls back to DEFAULT_ANCHORS instead of crashing
when the labels folder is unusable.
"""

import numpy as np
import pytest
import torch

from models.anchors import compute_anchors_from_labels, load_label_sizes
from models.target_builder import DEFAULT_ANCHORS


def _write_labels(labels_dir, sizes, per_file=20):
    labels_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(sizes), per_file):
        chunk = sizes[i:i + per_file]
        lines = [f"0 0.5 0.5 {w:.6f} {h:.6f}" for w, h in chunk]
        (labels_dir / f"img{i:05d}.txt").write_text("\n".join(lines), encoding="utf-8")


def _three_cluster_sizes(seed=0):
    rng = np.random.RandomState(seed)
    small = np.stack([rng.normal(0.010, 0.001, 200), rng.normal(0.020, 0.001, 200)], axis=1)
    mid   = np.stack([rng.normal(0.030, 0.002, 200), rng.normal(0.040, 0.002, 200)], axis=1)
    big   = np.stack([rng.normal(0.060, 0.003, 200), rng.normal(0.080, 0.003, 200)], axis=1)
    return np.abs(np.concatenate([small, mid, big]))


class TestComputeAnchors:
    def test_recovers_clusters_sorted_by_area(self, tmp_path):
        labels = tmp_path / "labels"
        _write_labels(labels, _three_cluster_sizes())

        anchors = compute_anchors_from_labels(labels, num_anchors=3, seed=1)

        assert anchors.shape == (3, 2)
        assert anchors.dtype == torch.float32
        areas = anchors[:, 0] * anchors[:, 1]
        assert torch.all(areas[1:] >= areas[:-1]), "anchors must be area-sorted"
        # Cluster medians recovered to reasonable tolerance.
        assert abs(anchors[0, 0].item() - 0.010) < 0.005
        assert abs(anchors[1, 1].item() - 0.040) < 0.010
        assert abs(anchors[2, 1].item() - 0.080) < 0.010

    def test_deterministic_for_fixed_seed(self, tmp_path):
        labels = tmp_path / "labels"
        _write_labels(labels, _three_cluster_sizes())
        a1 = compute_anchors_from_labels(labels, num_anchors=3, seed=7)
        a2 = compute_anchors_from_labels(labels, num_anchors=3, seed=7)
        assert torch.equal(a1, a2)

    def test_falls_back_on_too_few_boxes(self, tmp_path):
        labels = tmp_path / "labels"
        _write_labels(labels, [(0.02, 0.03)])
        anchors = compute_anchors_from_labels(labels, num_anchors=3)
        assert torch.equal(anchors, DEFAULT_ANCHORS)

    def test_falls_back_on_missing_folder(self, tmp_path):
        anchors = compute_anchors_from_labels(tmp_path / "nope", num_anchors=3)
        assert torch.equal(anchors, DEFAULT_ANCHORS)


class TestLoadLabelSizes:
    def test_ignores_malformed_lines(self, tmp_path):
        labels = tmp_path / "labels"
        labels.mkdir()
        (labels / "a.txt").write_text(
            "0 0.5 0.5 0.02 0.03\nnot a label line\n0 0.5\n", encoding="utf-8"
        )
        sizes = load_label_sizes(labels)
        assert sizes.shape == (1, 2)


class TestEarlyStopMetric:
    """
    The 7-seed server sweep showed val loss still falling at epoch
    66-102 while val AP peaked at 16-40. Under the default "both"
    policy patience never fires and most of a run is wasted; the "ap"
    policy stops when AP itself plateaus.
    """

    @staticmethod
    def _trainer(tmp_path, metric):
        import torch
        import torch.nn as nn
        from training.trainer import Trainer
        cfg = {
            "lambda_coord": 5.0, "lambda_noobj": 0.5, "learning_rate": 1e-3,
            "weight_decay": 0.0, "epochs": 1, "patience": 3,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "log_dir": str(tmp_path / "logs"),
        }
        if metric is not None:
            cfg["early_stop_metric"] = metric
        return Trainer(nn.Conv2d(3, 3, 1), [], [], cfg,
                       torch.device("cpu"), grid_size=8)

    def test_ap_policy_ignores_loss_only_improvement(self, tmp_path):
        t = self._trainer(tmp_path, "ap")
        counts, improved = t.patience_decision(True, False, True)
        assert counts and not improved, "loss-only gains must not reset AP patience"

    def test_ap_policy_resets_on_ap_gain(self, tmp_path):
        t = self._trainer(tmp_path, "ap")
        assert t.patience_decision(False, True, True) == (True, True)

    def test_ap_policy_skips_epochs_without_metrics(self, tmp_path):
        t = self._trainer(tmp_path, "ap")
        counts, improved = t.patience_decision(False, False, False)
        assert not counts, "epochs without computed metrics must not count"
        assert not improved

    def test_default_is_both(self, tmp_path):
        t = self._trainer(tmp_path, None)
        assert t.early_stop_metric == "both"
        assert t.patience_decision(True, False, True) == (True, True)
        assert t.patience_decision(False, True, True) == (True, True)
        assert t.patience_decision(False, False, True) == (True, False)

    def test_loss_policy(self, tmp_path):
        t = self._trainer(tmp_path, "loss")
        assert t.patience_decision(True, False, True) == (True, True)
        assert t.patience_decision(False, True, True) == (True, False)

    def test_rejects_unknown_metric(self, tmp_path):
        with pytest.raises(ValueError, match="early_stop_metric"):
            self._trainer(tmp_path, "nonsense")

    def test_only_server_configs_use_ap_policy(self):
        from pathlib import Path
        from config.config_loader import load_config
        root = Path(__file__).parent.parent
        for name in ("config_server.yaml", "config_bambi_frames.yaml"):
            cfg = load_config(root / "config" / name)
            assert cfg["training"]["early_stop_metric"] == "ap", name
        for other in ("config.yaml", "config_baseline.yaml"):
            cfg = load_config(root / "config" / other)
            assert cfg["training"]["early_stop_metric"] == "both", (
                f"{other} should keep the default 'both' policy"
            )
