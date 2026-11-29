"""
scripts/audit_label_classes.py
-------------------------------
Diagnostic tool: count how many DISTINCT class IDs exist across all
YOLO .txt label files in a merged dataset.

Why this matters
----------------
DeerDataset._load_boxes() discards the class ID from every label line
and treats every box as "deer" (binary detection). That's correct ONLY
if every source dataset you merged in used the SAME class ID for deer,
and every other class was excluded before merging.

Roboflow exports use per-dataset numbering: in one export "0" might
mean "deer", in another "0" might mean "person" and "deer" is "1".
If you merged label files from multiple exports without reconciling
their class numbering first, you may have silently taught the model
that humans (or foxes, or whatever the other classes were) ARE deer --
because their boxes got blindly relabeled as class 0 by our loader.

This script does NOT fix anything. It tells you whether you have a
problem worth fixing: run it, then look at the per-class counts.

Usage
-----
    python scripts/audit_label_classes.py dataset/labels
    python scripts/audit_label_classes.py dataset/labels --classes-file classes.txt
"""

import argparse
import sys
from collections import Counter
from pathlib import Path


def load_class_names(classes_file: str) -> dict[int, str]:
    """
    Parse a classes.txt (one name per line, line number = class id) or
    a YOLO data.yaml (with a top-level `names:` list or dict) into
    {class_id: name}. Many Roboflow exports include one of these.
    """
    path = Path(classes_file)

    if path.suffix in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        names = data.get("names", {})
        if isinstance(names, list):
            return {i: n for i, n in enumerate(names)}
        return {int(k): v for k, v in names.items()}

    lines = path.read_text(encoding="utf-8").splitlines()
    return {i: name.strip() for i, name in enumerate(lines) if name.strip()}


def audit_labels(labels_dir: str) -> dict[int, int]:
    """
    Count how many bounding boxes use each class ID across every
    .txt file in labels_dir.

    Returns:
        dict[int, int]: Box count per class ID, e.g. {0: 845, 1: 23, 2: 7}.
    """
    labels_dir = Path(labels_dir)
    if not labels_dir.exists():
        raise FileNotFoundError(f"'{labels_dir}' does not exist")

    class_counts = Counter()
    files_with_multiple_classes = []

    for label_path in sorted(labels_dir.glob("*.txt")):
        classes_in_this_file = set()

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            class_counts[class_id] += 1
            classes_in_this_file.add(class_id)

        if len(classes_in_this_file) > 1:
            files_with_multiple_classes.append((label_path.name, classes_in_this_file))

    return dict(class_counts), files_with_multiple_classes


def main():
    """Count class IDs across a label folder and print the counts and mixed files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_dir", help="Folder containing YOLO .txt label files")
    parser.add_argument("--classes-file", default=None,
                        help="Optional classes.txt or data.yaml to resolve "
                             "class IDs to human-readable names")
    args = parser.parse_args()

    class_counts, mixed_files = audit_labels(args.labels_dir)

    if not class_counts:
        print("No bounding boxes found -- check the path.")
        sys.exit(0)

    class_names = load_class_names(args.classes_file) if args.classes_file else {}

    print(f"Scanned: {args.labels_dir}\n")
    print("Box count per class ID:")
    total = sum(class_counts.values())
    for class_id in sorted(class_counts):
        count = class_counts[class_id]
        name = f" ({class_names[class_id]})" if class_id in class_names else ""
        print(f"  class {class_id}{name}: {count:6d} boxes  ({100*count/total:.1f}%)")

    print()
    if len(class_counts) == 1:
        only_id = next(iter(class_counts))
        print(f"Only ONE class ID ({only_id}) found across all labels.")
        print("This is consistent with a clean, deer-only merged dataset.")
        print("(It does NOT prove every box is actually a deer -- it only")
        print(" rules out the specific 'multiple species merged under one")
        print(" ID' failure mode. Spot-check a sample of images visually")
        print(" if you still see odd false positives.)")
    else:
        print(f"FOUND {len(class_counts)} DIFFERENT class IDs in your merged labels.")
        print("This strongly suggests multiple species/categories from")
        print("different source datasets got merged WITHOUT reconciling")
        print("their class numbering -- meaning some of your 'deer' boxes")
        print("may actually be humans, foxes, or whatever else the smaller")
        print("class ID(s) represent in their original dataset.")
        print()
        print(f"{len(mixed_files)} individual files contain more than one")
        print("class ID within the same image:")
        for name, classes in mixed_files[:10]:
            print(f"    {name}: classes {sorted(classes)}")
        if len(mixed_files) > 10:
            print(f"    ... and {len(mixed_files) - 10} more")
        print()
        print("Next step: open a few images for each minority class ID")
        print("and check visually what they actually show (or pass")
        print("--classes-file if you have one, to resolve names directly).")
        print("Once you know what each ID represents, set them in")
        print("config.yaml's class_policy section:")
        print()
        print("  class_policy:")
        print("    deer_class_ids: [...]     # IDs that are deer/roe-deer/etc")
        print("    ignore_class_ids: [...]   # IDs that are person/fox/etc")
        print()
        print("DeerDataset reads this at load time -- no need to edit or")
        print("rewrite any .txt label files by hand.")


if __name__ == "__main__":
    main()
