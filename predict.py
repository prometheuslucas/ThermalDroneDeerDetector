"""
predict.py
----------
Run a trained DeerDetector checkpoint on a single image or a folder.

The model is built from the config's `model:` section and decoded with the
anchors and the xy-offset mode stored in the checkpoint, exactly as in
evaluate.py, so the config must match the one the checkpoint was trained with.

Usage:
    python predict.py --source path/to/frame.jpg --checkpoint checkpoints/best_ap.pt \
        --config config/config_server.yaml
    python predict.py --source dataset/test/images/ --checkpoint checkpoints/best_ap.pt \
        --config config/config_server.yaml --conf 0.3
"""

import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.config_loader import load_config
from data.transforms import ValTransform
from models.decode import decode_predictions
from models.detector import build_detector
from models.target_builder import DEFAULT_ANCHORS
from training.metrics import non_maximum_suppression


def draw_boxes(image, boxes, scores):
    """Draw predicted boxes with their scores onto an image.

    Args:
        image (PIL.Image.Image): The original image (modified in place).
        boxes (torch.Tensor): Boxes of shape (N, 4), normalised xyxy.
        scores (torch.Tensor): Confidence per box, shape (N,).

    Returns:
        PIL.Image.Image: The same image with the boxes drawn on it.
    """
    draw = ImageDraw.Draw(image)
    W, H = image.size

    for (x1, y1, x2, y2), score in zip(boxes.tolist(), scores.tolist()):
        px1, py1, px2, py2 = int(x1*W), int(y1*H), int(x2*W), int(y2*H)
        draw.rectangle([px1, py1, px2, py2], outline=(0, 255, 0), width=2)

        label = f"deer {score:.2f}"
        try:
            font = ImageFont.truetype("arial.ttf", size=12)
        except (IOError, OSError):
            font = ImageFont.load_default()
        draw.text((px1 + 2, py1 + 2), label, fill=(0, 255, 0), font=font)

    return image


def load_model(checkpoint_path, cfg, device):
    """Build the detector from the config and load a checkpoint into it.

    Args:
        checkpoint_path (str): Path to a checkpoint written by the Trainer.
        cfg (dict): The loaded config; its `model:` section must match the
            checkpoint's architecture.
        device (torch.device): Device to put the model on.

    Returns:
        tuple: The model in eval mode and the anchors to decode with
        (from the checkpoint, DEFAULT_ANCHORS for old checkpoints).
    """
    model = build_detector(cfg["model"])

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    # The checkpoint knows whether it was trained with neighbour-cell
    # assignment, overriding whatever the current config says.
    if "neighbor_cells" in checkpoint:
        model.extended_offsets = bool(checkpoint["neighbor_cells"])
    model.to(device)
    model.eval()

    epoch    = checkpoint.get("epoch", "?")
    val_loss = checkpoint.get("val_loss", float("nan"))
    print(f"Loaded checkpoint: epoch {epoch}, val_loss {val_loss:.4f}")
    return model, checkpoint.get("anchors", DEFAULT_ANCHORS)


def predict_image(image_path, model, anchors, transform, grid_size, device,
                  conf_threshold, iou_threshold):
    """Detect deer in one image.

    Args:
        image_path (Path): The image file.
        model (DeerDetector): The loaded model in eval mode.
        anchors (torch.Tensor): Anchor priors of shape (A, 2) to decode with.
        transform (ValTransform): Resizes and normalises the image.
        grid_size (int): Cells per side of the output grid.
        device (torch.device): Device the model is on.
        conf_threshold (float): Minimum confidence of a kept box.
        iou_threshold (float): IoU above which NMS merges two boxes.

    Returns:
        tuple: Boxes of shape (N, 4), normalised xyxy, and their scores (N,).
    """
    original = Image.open(image_path).convert("RGB")
    tensor, _ = transform(original, np.zeros((0, 4), dtype=np.float32))
    tensor = tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        raw = model(tensor, apply_sigmoid=True)

    raw_single = raw[0]
    boxes, scores = decode_predictions(raw_single, grid_size, anchors, conf_threshold)

    if boxes.shape[0] == 0:
        return boxes, scores

    kept = non_maximum_suppression(boxes, scores, iou_threshold, center_dist_threshold=0.05)
    return boxes[kept], scores[kept]


def main() -> None:
    """Run the detector on an image or a folder and save annotated copies."""
    parser = argparse.ArgumentParser(description="Run deer detector on images")
    parser.add_argument("--source",     required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config",     default="config/config.yaml")
    parser.add_argument("--conf",       type=float, default=0.5)
    parser.add_argument("--iou",        type=float, default=0.30)
    parser.add_argument("--output",     default="predictions")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, anchors = load_model(args.checkpoint, cfg, device)
    transform = ValTransform(image_size=cfg["data"]["image_size"])
    grid_size = cfg["data"]["image_size"] // (2 ** cfg["model"]["backbone_blocks"])

    source = Path(args.source)
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

    if source.is_dir():
        image_paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        image_paths = [source]

    if not image_paths:
        print(f"No images found at '{source}'")
        return

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_detections = 0

    for img_path in image_paths:
        boxes, scores = predict_image(
            img_path, model, anchors, transform, grid_size, device, args.conf, args.iou
        )
        n = boxes.shape[0]
        total_detections += n

        original  = Image.open(img_path).convert("RGB")
        annotated = draw_boxes(original, boxes, scores)
        out_path  = out_dir / img_path.name
        annotated.save(out_path)

        status = f"{n} deer" if n > 0 else "no deer"
        print(f"  {img_path.name}: {status} -> {out_path}")

    print(f"\nDone. {total_detections} detections across {len(image_paths)} images.")
    print(f"Annotated images saved to: {out_dir}/")


if __name__ == "__main__":
    main()
