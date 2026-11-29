"""
tests/test_compare_predictions.py
---------------------------------
The cross-model scorer precomputes IoU matrices for speed (a
focal-loss model dumped at a 0.05 floor carries ~60k detections, so
recomputing IoU per swept threshold would take minutes per model).
These tests assert the fast path is EQUIVALENT to the original
matcher, so the optimisation cannot quietly become a second, divergent
metric -- this project already found real bugs caused by two
implementations of one rule drifting apart.
"""

import numpy as np
import torch

from compare_predictions import family, iou_matrix, match_from_matrix
from evaluate import match_detections
from training.metrics import compute_iou


def _boxes(n, rng):
    """Random valid xyxy boxes in [0, 1]."""
    xy = rng.random((n, 2)) * 0.8
    wh = rng.random((n, 2)) * 0.2 + 0.01
    return np.concatenate([xy, xy + wh], axis=1).astype(np.float32)


class TestIoUMatrixMatchesProjectIoU:
    def test_agrees_elementwise_with_compute_iou(self):
        rng = np.random.default_rng(0)
        pred, gt = _boxes(15, rng), _boxes(6, rng)
        mat = iou_matrix(pred, gt)
        for i in range(len(pred)):
            for j in range(len(gt)):
                expected = compute_iou(torch.tensor(pred[i]).unsqueeze(0),
                                       torch.tensor(gt[j]).unsqueeze(0)).item()
                assert abs(mat[i, j] - expected) < 1e-5, (i, j)

    def test_handles_empty_inputs(self):
        rng = np.random.default_rng(1)
        assert iou_matrix(np.zeros((0, 4), np.float32), _boxes(3, rng)).shape == (0, 3)
        assert iou_matrix(_boxes(3, rng), np.zeros((0, 4), np.float32)).shape == (3, 0)


class TestMatchFromMatrixMatchesMatchDetections:
    def test_agrees_on_random_cases(self):
        rng = np.random.default_rng(42)
        for _ in range(30):
            n_pred, n_gt = int(rng.integers(0, 12)), int(rng.integers(0, 5))
            pred, gt = _boxes(n_pred, rng), _boxes(n_gt, rng)
            mat = iou_matrix(pred, gt)
            fast = match_from_matrix(mat, np.arange(n_pred), 0.5)
            slow = match_detections(torch.from_numpy(pred), torch.from_numpy(gt), 0.5)
            assert fast == slow, (n_pred, n_gt, fast, slow)

    def test_agrees_on_overlapping_boxes_where_ties_matter(self):
        """Near-duplicate predictions on one GT -- the case where a
        different tie-break would show up as a different FP count."""
        gt = np.array([[0.40, 0.40, 0.60, 0.60]], dtype=np.float32)
        pred = np.array([[0.40, 0.40, 0.60, 0.60],
                         [0.41, 0.41, 0.61, 0.61],
                         [0.39, 0.39, 0.59, 0.59]], dtype=np.float32)
        fast = match_from_matrix(iou_matrix(pred, gt), np.arange(3), 0.5)
        slow = match_detections(torch.from_numpy(pred), torch.from_numpy(gt), 0.5)
        assert fast == slow == (1, 2, 0)

    def test_subset_selection_matches_prefiltered_call(self):
        """Scoring at a threshold must equal matching a pre-filtered array."""
        rng = np.random.default_rng(7)
        pred, gt = _boxes(20, rng), _boxes(4, rng)
        scores = rng.random(20).astype(np.float32)
        keep = np.nonzero(scores >= 0.5)[0]
        fast = match_from_matrix(iou_matrix(pred, gt), keep, 0.5)
        slow = match_detections(torch.from_numpy(pred[keep]),
                                torch.from_numpy(gt), 0.5)
        assert fast == slow


class TestFamily:
    def test_strips_the_seed(self):
        assert family("yolo26n-pretrained-seed101") == "yolo26n-pretrained"
        assert family("mine-seed7") == "mine"

    def test_leaves_unseeded_names_alone(self):
        assert family("some-model") == "some-model"
