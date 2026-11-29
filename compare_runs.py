"""
compare_runs.py
---------------
One-command overview of every training run: the current one plus
everything archived under checkpoints/previous_runs/. Lets you fire
off a series of runs and review them all later instead of analysing
each one as it finishes.

For each run: when it ran, epochs completed, best val loss, best val
AP@0.5 (and at which epoch), final val recall, and the config flags
that distinguish runs (from config_snapshot.yaml -- runs older than
the snapshot feature show '?').

Usage:
    python compare_runs.py
    python compare_runs.py --config config/config_baseline.yaml
"""

import argparse
import json
from pathlib import Path

import yaml

from config.config_loader import load_config

# Config keys worth showing side by side -- the ones that actually
# changed between experiments in this project.
FLAG_KEYS = [
    ("model", "neighbor_cells", "nbr"),
    ("augmentation", "mosaic", "mos"),
    ("model", "auto_anchors", "aanc"),
    ("training", "use_focal_loss", "focal"),
    ("training", "use_giou_loss", "giou"),
    ("model", "use_dilation", "dil"),
    ("training", "seed", "seed"),
]


def summarise_history(history_path: Path) -> dict | None:
    """Summarise one run's history.json.

    Args:
        history_path (Path): The run's history.json.

    Returns:
        dict | None: Epochs run, best val loss, best val AP@0.5 and its
        epoch, and the last val recall; None if the file is missing or empty.
    """
    if not history_path.exists():
        return None
    h = json.loads(history_path.read_text(encoding="utf-8"))
    if not h.get("epoch"):
        return None
    aps = [(a, e) for a, e in zip(h["val_ap50"], h["epoch"]) if a is not None]
    best_ap, best_ap_epoch = max(aps) if aps else (None, None)
    recalls = [r for r in h["val_recall"] if r is not None]
    return {
        "epochs": len(h["epoch"]),
        "best_val_loss": min(h["val_loss"]),
        "best_ap": best_ap,
        "best_ap_epoch": best_ap_epoch,
        "final_recall": recalls[-1] if recalls else None,
    }


def summarise_config(snapshot_path: Path) -> dict:
    """Read the config flags that distinguish runs from a config snapshot.

    Args:
        snapshot_path (Path): The run's config_snapshot.yaml.

    Returns:
        dict: Short label -> value for every key in FLAG_KEYS ("?" if the
        key is missing); empty if the run has no snapshot.
    """
    if not snapshot_path.exists():
        return {}
    cfg = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    out = {}
    for section, key, label in FLAG_KEYS:
        out[label] = cfg.get(section, {}).get(key, "?")
    return out


def fmt(value, spec="{:.3f}") -> str:
    """Format a table cell.

    Args:
        value: The value to show.
        spec (str): Format for floats.

    Returns:
        str: "-" for None, "on"/"off" for booleans, floats with `spec`,
        anything else as str().
    """
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return spec.format(value)
    return str(value)


def main() -> None:
    """Print one table row per training run, current and archived."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log_dir = Path(cfg["training"]["log_dir"])
    archive_root = Path(cfg["training"]["checkpoint_dir"]) / "previous_runs"

    runs = []
    if archive_root.exists():
        for run_dir in sorted(archive_root.iterdir()):
            stats = summarise_history(run_dir / "history.json")
            if stats:
                runs.append((run_dir.name, stats,
                             summarise_config(run_dir / "config_snapshot.yaml")))
    current = summarise_history(log_dir / "history.json")
    if current:
        runs.append(("CURRENT", current,
                     summarise_config(log_dir / "config_snapshot.yaml")))

    if not runs:
        print("No run histories found.")
        return

    flag_labels = [label for _, _, label in FLAG_KEYS]
    header = (f"{'run':<17} {'ep':>3} {'valloss':>8} {'bestAP':>7} {'@ep':>4} "
              f"{'recall':>7}  " + " ".join(f"{l:>5}" for l in flag_labels))
    print(header)
    print("-" * len(header))
    for name, s, flags in runs:
        flag_str = " ".join(f"{fmt(flags.get(l, '?')):>5}" for l in flag_labels)
        print(f"{name:<17} {s['epochs']:>3} {fmt(s['best_val_loss'], '{:.4f}'):>8} "
              f"{fmt(s['best_ap']):>7} {fmt(s['best_ap_epoch'], '{}'):>4} "
              f"{fmt(s['final_recall']):>7}  {flag_str}")

    print("\nNOTE: val numbers are only comparable between runs that used the")
    print("same split (same source data + pin policy). For test")
    print("numbers, run evaluate.py against a run's archived best_ap.pt.")


if __name__ == "__main__":
    main()
