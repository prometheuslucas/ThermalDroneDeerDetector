"""
plot_history.py
---------------
Plot per-epoch training curves from one or more runs' history.json --
the notebook's epoch view, as a standalone script that works over SSH
(headless matplotlib, no Jupyter needed).

Left panel : train/val loss, log scale, with LR-reduction markers.
Right panel: val recall and AP@0.5 per epoch, with the best-AP epoch
             marked. Precision is omitted: the Trainer measures it at a
             fixed conf=0.3 which is meaningless under focal loss.

Comparing loss and AP curves is the point -- they diverge. A run whose
val loss keeps falling to epoch 115 while AP peaked at 28 is overfitting
after 28, and best_ap.pt (not best.pt) holds the useful weights.

Usage:
    python plot_history.py                                  # current run (runs/history.json)
    python plot_history.py runs/history.json checkpoints/previous_runs/*/history.json
    python plot_history.py --out curves.png --labels seed42 seed7
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path: Path) -> dict:
    """Read a history.json written by the Trainer.

    Args:
        path (Path): The file.

    Returns:
        dict: Per-epoch lists (epoch, losses, learning rate, val metrics).
    """
    return json.loads(path.read_text(encoding="utf-8"))


def lr_drop_epochs(hist: dict) -> list:
    """Find the epochs where the learning rate was reduced.

    Args:
        hist (dict): A loaded history.

    Returns:
        list: Epoch numbers whose learning rate is lower than the epoch before.
    """
    lrs = hist.get("lr") or []
    return [hist["epoch"][i] for i in range(1, len(lrs)) if lrs[i] < lrs[i - 1]]


def main() -> None:
    """Plot loss and AP curves of one or more runs into one PNG."""
    parser = argparse.ArgumentParser()
    parser.add_argument("histories", nargs="*", default=["runs/history.json"],
                        help="Paths to history.json files (default: runs/history.json)")
    parser.add_argument("--labels", nargs="*", default=None,
                        help="Legend label per history (default: parent folder name)")
    parser.add_argument("--out", default="history_curves.png")
    args = parser.parse_args()

    paths = [Path(p) for p in args.histories]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Not found: {', '.join(str(m) for m in missing)}")

    labels = args.labels or [p.parent.name or str(p) for p in paths]
    if len(labels) != len(paths):
        raise SystemExit("--labels count must match the number of history files")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (path, label) in enumerate(zip(paths, labels)):
        hist = load(path)
        color = colors[i % len(colors)]
        epochs = hist["epoch"]

        axes[0].plot(epochs, hist["train_loss"], color=color, linestyle="--",
                     linewidth=1, alpha=0.7, label=f"{label} train")
        axes[0].plot(epochs, hist["val_loss"], color=color, linewidth=1.8,
                     label=f"{label} val")

        pts = [(e, a) for e, a in zip(epochs, hist["val_ap50"]) if a is not None]
        rec = [(e, r) for e, r in zip(epochs, hist["val_recall"]) if r is not None]
        if pts:
            ap_e, ap_v = zip(*pts)
            axes[1].plot(ap_e, ap_v, color=color, linewidth=2, label=f"{label} AP@0.5")
            best_ap = max(ap_v)
            best_e = ap_e[ap_v.index(best_ap)]
            axes[1].scatter([best_e], [best_ap], color=color, s=70, zorder=5)
            axes[1].annotate(f"{best_ap:.3f} @ {best_e}", (best_e, best_ap),
                             textcoords="offset points", xytext=(6, 6),
                             fontsize=9, color=color)
        if rec:
            r_e, r_v = zip(*rec)
            axes[1].plot(r_e, r_v, color=color, linewidth=1, linestyle=":",
                         alpha=0.8, label=f"{label} recall")

        # LR markers only for a single run (they'd clutter a comparison)
        if len(paths) == 1:
            for j, e in enumerate(lr_drop_epochs(hist)):
                for ax in axes:
                    ax.axvline(e, color="grey", linestyle=":", alpha=0.7,
                               label="LR halved" if j == 0 else None)

        # Divergence warning: best AP far from lowest val loss
        if pts:
            min_loss_epoch = epochs[hist["val_loss"].index(min(hist["val_loss"]))]
            if abs(min_loss_epoch - best_e) > max(5, 0.2 * len(epochs)):
                print(f"{label}: val loss bottoms at epoch {min_loss_epoch} but "
                      f"AP peaks at {best_e} -- loss and metric have diverged; "
                      f"use best_ap.pt, not best.pt.")

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_title("Training & validation loss")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which="both")

    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].set_title("Validation detection metrics")
    axes[1].set_ylim([0, 1.05]); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
