"""
data/mosaic.py
--------------
Single Responsibility: combine four training samples into one
mosaic image (YOLOv4-style augmentation, Bochkovskiy et al. 2020).

Scale-preserving variant: classic mosaic RESIZES four full images into
the quadrants, halving every object. Deer here are ~12px at 416 input,
so halving would push them below the smallest anchor and the useful
resolution limit. Instead each quadrant is a native-scale CROP of its
source image (biased to contain a deer when the source has one), so
object sizes are untouched while the model still sees four different
terrains, deer densities, and background textures per sample.
"""

import random

import torch
from torch.utils.data import Dataset


class MosaicDataset(Dataset):
    """
    Wraps an already-transformed dataset (samples: {image (C,S,S),
    boxes (N,4) normalised cxcywh, path}) and returns mosaic samples
    with probability `prob`, plain samples otherwise.

    Args:
        base (Dataset): The underlying (augmented) training dataset.
        prob (float): Probability of mosaicing a given sample (0 disables).
        min_visibility (float): Drop a box when less than this fraction of its area survives
            the crop -- a sliver of deer at a tile edge is a misleading
            training target.
        deer_crop_bias (float): Probability that a tile's crop window is centred near one of
            the source's deer instead of placed uniformly at random.
    """

    def __init__(self, base: Dataset, prob: float = 0.5,
                 min_visibility: float = 0.3, deer_crop_bias: float = 0.8):
        self.base = base
        self.prob = prob
        self.min_visibility = min_visibility
        self.deer_crop_bias = deer_crop_bias

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        if random.random() >= self.prob:
            return sample

        tiles = [sample] + [self.base[random.randrange(len(self.base))]
                            for _ in range(3)]

        image = sample["image"]
        channels, size = image.shape[0], image.shape[-1]
        half = size // 2

        canvas = torch.zeros(channels, size, size, dtype=image.dtype)
        out_boxes = []

        for tile, (oy, ox) in zip(tiles, ((0, 0), (0, 1), (1, 0), (1, 1))):
            crop, boxes_px = self._crop_tile(tile, half)
            canvas[:, oy * half:(oy + 1) * half, ox * half:(ox + 1) * half] = crop
            for bx0, by0, bx1, by1 in boxes_px:
                cx = (bx0 + bx1) / 2 + ox * half
                cy = (by0 + by1) / 2 + oy * half
                out_boxes.append([cx / size, cy / size,
                                  (bx1 - bx0) / size, (by1 - by0) / size])

        boxes = (torch.tensor(out_boxes, dtype=torch.float32)
                 if out_boxes else torch.zeros((0, 4), dtype=torch.float32))
        # Mirror DeerDataset's full sample schema -- collate_fn stacks
        # has_deer, so a mosaic sample must carry it too.
        return {
            "image":    canvas,
            "boxes":    boxes,
            "has_deer": torch.tensor(boxes.shape[0] > 0, dtype=torch.bool),
            "path":     sample["path"],
        }

    def _crop_tile(self, tile: dict, half: int):
        """Native-scale half x half crop + its surviving boxes (pixel
        coords relative to the crop)."""
        image = tile["image"]
        size = image.shape[-1]
        boxes = tile["boxes"]

        if boxes.shape[0] > 0 and random.random() < self.deer_crop_bias:
            box = boxes[random.randrange(boxes.shape[0])]
            jitter = half / 4
            x0 = box[0].item() * size - half / 2 + random.uniform(-jitter, jitter)
            y0 = box[1].item() * size - half / 2 + random.uniform(-jitter, jitter)
            x0 = int(min(max(x0, 0), size - half))
            y0 = int(min(max(y0, 0), size - half))
        else:
            x0 = random.randint(0, size - half)
            y0 = random.randint(0, size - half)

        crop = image[:, y0:y0 + half, x0:x0 + half]

        kept = []
        for cx, cy, bw, bh in boxes.tolist():
            bx0, bx1 = cx * size - bw * size / 2, cx * size + bw * size / 2
            by0, by1 = cy * size - bh * size / 2, cy * size + bh * size / 2
            ix0, iy0 = max(bx0, x0), max(by0, y0)
            ix1, iy1 = min(bx1, x0 + half), min(by1, y0 + half)
            if ix1 - ix0 < 2 or iy1 - iy0 < 2:
                continue  # gone or sub-2px sliver
            area = (bx1 - bx0) * (by1 - by0)
            if area <= 0 or ((ix1 - ix0) * (iy1 - iy0)) / area < self.min_visibility:
                continue
            kept.append((ix0 - x0, iy0 - y0, ix1 - x0, iy1 - y0))
        return crop, kept
