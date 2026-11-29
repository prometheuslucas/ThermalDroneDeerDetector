"""
export_jetson.py
----------------
Export a trained checkpoint for Jetson deployment.

Produces, in the output folder:
  deer_detector.onnx     -- raw model (B, A, G, G, 5) WITHOUT sigmoid;
                            apply sigmoid + decode on the CPU exactly
                            like models/decode.py does (numpy, no
                            torch needed on-device beyond the engine).
  deploy_meta.json       -- everything the decode step needs: anchors,
                            grid size, image size, extended-offsets
                            flag, and the recommended confidence
                            threshold.

On the Jetson, build a TensorRT engine from the ONNX:
  trtexec --onnx=deer_detector.onnx --saveEngine=deer_detector.trt --fp16

Usage:
    python export_jetson.py
    python export_jetson.py --checkpoint checkpoints/best_ap.pt --conf 0.8
"""

import argparse
import json
from pathlib import Path

import torch

from config.config_loader import load_config
from models.detector import build_detector
from models.target_builder import DEFAULT_ANCHORS


def main() -> None:
    """Export a checkpoint to ONNX and write deploy_meta.json for the decode step."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best_ap.pt")
    parser.add_argument("--output", default="export")
    parser.add_argument("--conf", type=float, default=0.8,
                        help="Recommended deployment confidence threshold "
                             "(pick from the val-set F1 sweep) -- recorded "
                             "in deploy_meta.json, not baked into the model.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = build_detector(cfg["model"])

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if "neighbor_cells" in ckpt:
        model.extended_offsets = bool(ckpt["neighbor_cells"])
    model.eval()

    anchors = ckpt.get("anchors", DEFAULT_ANCHORS)
    image_size = cfg["data"]["image_size"]
    grid_size = image_size // (2 ** cfg["model"]["backbone_blocks"])
    n_params = sum(p.numel() for p in model.parameters())

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export the RAW forward (no sigmoid): in-place sigmoid on tensor
    # slices traces poorly, and doing sigmoid+decode in numpy on the
    # CPU (a few thousand values) is negligible next to the conv net.
    dummy = torch.randn(1, 3, image_size, image_size)
    onnx_path = out_dir / "deer_detector.onnx"
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["image"], output_names=["raw_predictions"],
        opset_version=13,
        do_constant_folding=True,
    )

    meta = {
        "checkpoint": str(args.checkpoint),
        "epoch": ckpt.get("epoch"),
        "parameters": n_params,
        "image_size": image_size,
        "grid_size": grid_size,
        "num_anchors": int(anchors.shape[0]),
        "anchors": anchors.tolist(),
        "extended_offsets": bool(getattr(model, "extended_offsets", False)),
        "conf_threshold": args.conf,
        "nms": {"iou_threshold": 0.30, "center_dist_threshold": 0.05},
        "decode": "sigmoid on channels 0:2 and 4 (xy: *2-0.5 if "
                  "extended_offsets); cx=(gx+tx)/G; w=exp(clip(tw,-4,4))*anchor_w; "
                  "see models/decode.py",
        "tensorrt": "trtexec --onnx=deer_detector.onnx "
                    "--saveEngine=deer_detector.trt --fp16",
    }
    (out_dir / "deploy_meta.json").write_text(json.dumps(meta, indent=2),
                                              encoding="utf-8")

    size_mb = onnx_path.stat().st_size / 1024 ** 2
    print(f"Exported {onnx_path}  ({size_mb:.1f} MB, {n_params:,} params)")
    print(f"Metadata: {out_dir / 'deploy_meta.json'}")
    print("\nOn the Jetson:")
    print(f"  {meta['tensorrt']}")


if __name__ == "__main__":
    main()
