"""
data/background_augmentation.py
--------------------------------
Augmentations that generate synthetic background diversity from images
you already have, addressing deer/background class imbalance without
needing a separate background dataset.

PARAMETER ORDER CONVENTION (applied consistently across this file and
the rest of the project):
    1. data / content   (image, boxes, images_dir, labels_dir, ...)
    2. destination paths (output_dir)
    3. size parameters    (crop_size, max_size, image_size)
    4. count parameters   (n_crops, n_holes)
    5. threshold / probability parameters (min_empty_fraction, tolerance)
    6. safety / mode flags (dry_run, seed) last

References
----------
Devries & Taylor (2017). "Improved Regularization of CNNs with Cutout."
  arXiv:1708.04552
Zhang et al. (2018). "mixup: Beyond Empirical Risk Minimization." ICLR 2018.
  arXiv:1710.09412
Bongini et al. (2021). "Partially Fake It Till You Make It: Mixing Real
  and Fake Thermal Images for Improved Object Detection." arXiv:2106.13603
"""

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image as PILImage


# ── 1. CutOut ────────────────────────────────────────────────────────────

class CutOut:
    """
    Randomly mask out n_holes square patches from an image tensor.

    Parameter order: size (max_size) before count (n_holes), matching
    the convention used by extract_background_crops() below.

    Args:
        max_size (float): Maximum patch side length as fraction of image size (e.g. 0.2 = 20%).
        n_holes (int): Number of patches to cut out.
        fill_value (float): Pixel value to fill the masked region. 0.0 = black, which reads as
            deep shadow in thermal imagery rather than an unnatural artifact.
    """

    def __init__(
        self,
        max_size: float = 0.2,
        n_holes: int = 3,
        fill_value: float = 0.0,
    ):
        self.max_size   = max_size
        self.n_holes    = n_holes
        self.fill_value = fill_value

    def __call__(
        self,
        image: torch.Tensor,    # (C, H, W)
        boxes: np.ndarray,      # (N, 4) cx cy w h, normalised
    ) -> tuple[torch.Tensor, np.ndarray]:
        C, H, W = image.shape
        image = image.clone()

        for _ in range(self.n_holes):
            patch_w = random.uniform(0.05, self.max_size)
            patch_h = random.uniform(0.05, self.max_size)
            cx = random.uniform(patch_w / 2, 1 - patch_w / 2)
            cy = random.uniform(patch_h / 2, 1 - patch_h / 2)

            x1 = int((cx - patch_w / 2) * W)
            y1 = int((cy - patch_h / 2) * H)
            x2 = int((cx + patch_w / 2) * W)
            y2 = int((cy + patch_h / 2) * H)

            image[:, y1:y2, x1:x2] = self.fill_value

        # Boxes are kept as-is: small occlusions partially hide the animal
        # but don't remove it from the image.
        return image, boxes


# ── 2. MixUp ─────────────────────────────────────────────────────────────

class MixUp:
    """
    Blend two (image, boxes) pairs together.

    Best used by blending a DEER image (alpha~0.7) with a BACKGROUND
    crop (alpha~0.3) to create a "faint deer" training example.

    Args:
        alpha_range (tuple): (min, max) range for the mixing coefficient.
    """

    def __init__(self, alpha_range: tuple[float, float] = (0.6, 0.8)):
        self.alpha_range = alpha_range

    def __call__(
        self,
        image_a: torch.Tensor,
        boxes_a: np.ndarray,
        image_b: torch.Tensor,
        boxes_b: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        alpha = random.uniform(*self.alpha_range)
        blended = alpha * image_a + (1 - alpha) * image_b

        if len(boxes_a) > 0 and len(boxes_b) > 0:
            combined_boxes = np.concatenate([boxes_a, boxes_b], axis=0)
        elif len(boxes_a) > 0:
            combined_boxes = boxes_a
        elif len(boxes_b) > 0:
            combined_boxes = boxes_b
        else:
            combined_boxes = np.zeros((0, 4), dtype=np.float32)

        return blended, combined_boxes


# ── 3. Background crop mining ─────────────────────────────────────────────

def extract_background_crops(
    image: torch.Tensor,          # (C, H, W)
    boxes: np.ndarray,            # (N, 4) cx cy w h, normalised
    crop_size: int = 128,
    n_crops: int = 4,
    min_empty_fraction: float = 1,
) -> list[torch.Tensor]:
    """
    Extract patches from a deer image that contain NO deer.

    Parameter order (reference convention for this module):
        image, boxes  -> data
        crop_size     -> size
        n_crops       -> count
        min_empty_fraction -> threshold

    Args:
        image (torch.Tensor): Image of shape (C, H, W).
        boxes (torch.Tensor): Boxes of shape (N, 4) as normalised cx, cy, w, h.
        crop_size (int): Pixel size of the square crop to extract.
        n_crops (int): Maximum number of background crops to extract per image.
        min_empty_fraction (float): Minimum fraction of crop area that must be box-free to be kept.

    Returns:
        list[torch.Tensor]: Background crops of shape (C, crop_size, crop_size).
    """
    C, H, W = image.shape
    crops    = []
    attempts = 0
    max_attempts = n_crops * 20

    while len(crops) < n_crops and attempts < max_attempts:
        attempts += 1

        if W <= crop_size or H <= crop_size:
            break
        x1 = random.randint(0, W - crop_size)
        y1 = random.randint(0, H - crop_size)
        x2 = x1 + crop_size
        y2 = y1 + crop_size

        cx1_n, cy1_n = x1 / W, y1 / H
        cx2_n, cy2_n = x2 / W, y2 / H

        overlaps_deer = False
        for box in boxes:
            bcx, bcy, bw, bh = box
            bx1, by1 = bcx - bw / 2, bcy - bh / 2
            bx2, by2 = bcx + bw / 2, bcy + bh / 2

            ix1, iy1 = max(cx1_n, bx1), max(cy1_n, by1)
            ix2, iy2 = min(cx2_n, bx2), min(cy2_n, by2)

            if ix2 > ix1 and iy2 > iy1:
                inter_area = (ix2 - ix1) * (iy2 - iy1)
                crop_area  = (cx2_n - cx1_n) * (cy2_n - cy1_n)
                if inter_area / (crop_area + 1e-6) > (1 - min_empty_fraction):
                    overlaps_deer = True
                    break

        if not overlaps_deer:
            crop = image[:, y1:y2, x1:x2]
            crop_pil = TF.to_pil_image(crop)
            crop_pil = TF.resize(crop_pil, [crop_size, crop_size])
            crops.append(TF.to_tensor(crop_pil))

    return crops


# ── 4. Save background crops to disk ─────────────────────────────────────

def mine_backgrounds_from_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    crop_size: int = 128,
    n_crops_per_image: int = 3,
) -> int:
    """
    Walk an existing labelled dataset, extract background crops from
    each image, and save them as new images with empty label files.

    Parameter order matches extract_background_crops(): data paths,
    destination path, then size (crop_size) before count
    (n_crops_per_image).

    Args:
        images_dir (str): Folder with the source images.
        labels_dir (str): Folder with the matching YOLO label files.
        output_dir (str): Where to save the new background images and empty labels.
        crop_size (int): Pixel size of each square background crop.
        n_crops_per_image (int): Max crops to attempt extracting per source image.

    Returns:
        int: Number of background crops saved.
    """
    src_img = Path(images_dir)
    src_lbl = Path(labels_dir)
    dst_img = Path(output_dir) / "images"
    dst_lbl = Path(output_dir) / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    IMAGE_EXT = {".jpg", ".jpeg", ".png"}
    saved = 0

    for img_path in sorted(src_img.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXT:
            continue

        pil_img = PILImage.open(img_path).convert("RGB")
        tensor  = TF.to_tensor(pil_img)

        lbl_path = src_lbl / (img_path.stem + ".txt")
        boxes = []
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append(list(map(float, parts[1:5])))
        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)

        crops = extract_background_crops(
            tensor, boxes,
            crop_size=crop_size,
            n_crops=n_crops_per_image,
        )

        for i, crop in enumerate(crops):
            name = f"bg_{img_path.stem}_{i:02d}.jpg"
            TF.to_pil_image(crop).save(dst_img / name)
            (dst_lbl / (f"bg_{img_path.stem}_{i:02d}.txt")).write_text("", encoding="utf-8")
            saved += 1

    print(f"Saved {saved} background crops to {output_dir}")
    return saved
