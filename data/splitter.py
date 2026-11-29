"""
data/splitter.py
----------------
Single Responsibility: splits image/label file pairs into
train / val / test subsets, optionally filtering out non-thermal
(colour) images first.

Splits by GROUP (source video/sequence), not by individual image.
Drone footage datasets are usually exported as consecutive frames from
one flight (e.g. "DJI_20230914180444_0001_S_MP4-113.jpg",
"...-116.jpg", "...-121.jpg"). Consecutive frames from the same flight
are near-duplicates of each other -- same terrain, same lighting,
often the same animal a few frames apart. Splitting per-image at
random can put frame 113 in train and frame 116 (near-identical) in
test, which is train/test leakage: the model can partly "memorise"
that specific patch of terrain rather than generalise, and the
resulting test score doesn't mean what you think it means. It also
means results become non-comparable across runs, since every time the
dataset changes the random per-image draw shifts which frames land in
test -- you could be comparing scores on two effectively different
test sets, not before/after performance of the same model.

Group-based splitting keeps every frame from the same source sequence
entirely within ONE split, so test performance reflects genuine
generalisation to unseen footage.

Labels are RESOLVED, not copied. The source labels carry the merged
datasets' original class ids (0=deer, 1=Person, 2=roe-deer); the split
receives single-class labels with ignored classes already dropped, so
the split folders are self-describing: any tool pointed at them --
Ultralytics, another framework, a human reading a .txt -- sees the
actual task without needing to know ClassPolicy exists. Images left
with no boxes become explicit background frames (empty label file).

Also writes a small manifest file recording exactly which source
images went into the split, plus the settings that shaped it.
prepare_and_train.py uses this manifest to detect when the source
dataset or those settings changed (images added or removed,
filter_grayscale toggled, pinned groups edited, class policy changed)
so it knows to re-split instead of silently reusing a stale split.
"""

import json
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from data.class_policy import ClassPolicy
from data.pin_policy import (
    PinPolicy, compute_group_stats, read_deer_boxes, select_pinned,
)

MANIFEST_FILENAME = "split_manifest.json"
# Every deer box is written to the split with this class id. The
# detector is single-class by construction (5 outputs per anchor, no
# class dimension), so the mapping is a constant rather than something
# ClassPolicy needs to express.
DEER_OUTPUT_CLASS = 0

# Matches a Roboflow export suffix like "_jpg.rf.<32-char-hash>" so it
# can be stripped when computing a group key.
_ROBOFLOW_SUFFIX_RE = re.compile(r"_jpg\.rf\.[A-Za-z0-9]+$", re.IGNORECASE)
# Matches a trailing frame index like "-113" right before the suffix.
_FRAME_INDEX_RE = re.compile(r"-\d+$")
# VLC snapshots are named for the WALL-CLOCK MOMENT the screenshot was
# taken ("vlcsnap-2022-12-09-11h06m47s608"), not video id + frame
# index, so the generic rules above give every frame its own group.
# Measured on this dataset: 158 such files, one continuous 4.5-minute
# capture at a median 1s interval, 62% of consecutive pairs
# near-identical and 5.4x more similar to their neighbour than to a
# random frame from the same clip -- i.e. one scene, not 158 samples.
# Left ungrouped they leaked across train/val/test (95/35/28).
# Grouping by capture DATE is deliberately coarse: over-grouping only
# costs data, under-grouping leaks.
_VLCSNAP_RE = re.compile(r"^(vlcsnap-\d{4}-\d{2}-\d{2})-", re.IGNORECASE)


def is_grayscale_image(image_path: Path, tolerance: int = 10) -> bool:
    """
    Quick check whether an image is true black-and-white thermal data.

    A genuine thermal frame has R == G == B at every pixel (single
    sensor channel, even if saved as a 3-channel JPEG). A real photo
    or an RGB/thermal composite has pixels where the channels diverge.

    Sampling every 8th pixel keeps this fast with no real loss of
    accuracy -- color content, if present, shows up everywhere in a
    photo, not just at specific pixel positions.
    """
    arr = np.array(Image.open(image_path).convert("RGB"))
    sample = arr[::8, ::8]
    is_color = (sample.max(axis=2).astype(int) - sample.min(axis=2).astype(int) > tolerance).any()
    return not is_color


def _write_resolved_label(src: Path, dst: Path, policy: ClassPolicy) -> tuple[int, int]:
    """
    Write one split label file with the class policy applied.

    Deer boxes are re-emitted as DEER_OUTPUT_CLASS; ignored classes are
    dropped. An empty file is always written -- for an image whose
    boxes were all dropped, and for one that never had a label file --
    so "background" is explicit in the split rather than inferred from
    a missing file.

    Returns (kept_boxes, dropped_boxes).
    """
    boxes, dropped = read_deer_boxes(src, policy)
    lines = [f"{DEER_OUTPUT_CLASS} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
             for cx, cy, bw, bh in boxes]
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines), dropped


# BAMBI's detection frames, exported through Roboflow (Zenodo 15773102
# and the "bambi_detect" project), are named "<flight>_<frame>", e.g.
# "152_14393_jpg.rf.HASH.jpg": the BAMBI flight number and the MOT frame
# number (verified against this project's own BAMBI extraction, where
# 1,130 frames carry the same flight and frame). The generic rules gave
# each of the 19,252 frames its own group, so the near-identical frames
# of one flight (median 68 per flight) would scatter across splits.
# They get the key this project's own BAMBI frames already use.
_BAMBI_EXPORT_RE = re.compile(
    r"^(\d+)_\d+(?:_(?:jpe?g|png))?(?:\.rf(?:\.[A-Za-z0-9]+)?)?$",
    re.IGNORECASE)


def extract_group_key(filename: str) -> str:
    """
    Derive a "same source sequence" key from a filename, so frames
    from the same drone flight/video can be kept together in one
    split.

    Handles the common pattern seen in this project's merged data:
        "DJI_20230914180444_0001_S_MP4-113_jpg.rf.HASH.jpg"
        -> group key "DJI_20230914180444_0001_S_MP4"

    and BAMBI detection exports named "<flight>_<frame>":
        "152_14393_jpg.rf.HASH.jpg" -> group key "bambi_flight152"

    For filenames that don't match this pattern (background crops,
    single photos, other export formats), the function falls back to
    using the full stem as its own group -- meaning such images are
    still split individually at random, same as before. This is a
    heuristic, not a guarantee: if you merge a dataset with a totally
    different naming convention for sequential frames, check a sample
    of extracted group keys to confirm frames are grouping as
    expected (print the result of this function over a directory
    listing before trusting a full re-split).

    Args:
        filename (str): Just the filename (with or without extension), not full path.

    Returns:
        str: The group key.
    """
    stem = Path(filename).stem

    vlc = _VLCSNAP_RE.match(stem)
    if vlc:
        return vlc.group(1).lower()

    bambi = _BAMBI_EXPORT_RE.match(stem)
    if bambi:
        return f"bambi_flight{int(bambi.group(1))}"

    stem = _ROBOFLOW_SUFFIX_RE.sub("", stem)
    stem = _FRAME_INDEX_RE.sub("", stem)
    return stem if stem else Path(filename).stem


def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    val_split: float = 0.15,
    test_split: float = 0.10,
    seed: int = 42,
    filter_grayscale: bool = False,
    max_images_per_group: int = 30,
    pin_policy: PinPolicy | None = None,
    class_policy: ClassPolicy | None = None,
) -> dict[str, int]:
    """
    Copy images and labels into train / val / test subfolders.

    Splitting happens at the GROUP level (see extract_group_key), not
    per image, so frames from the same source video/sequence always
    land entirely within one split -- no train/test leakage of
    near-duplicate video frames.

    Args:
        images_dir (str): Folder with the source images.
        labels_dir (str): Folder with the matching label files.
        output_dir (str): Folder that receives train/, val/, test/ and the
            split manifest.
        val_split (float): Target fraction of images for validation.
        test_split (float): Target fraction of images for test.
        seed (int): Seed for shuffling the groups.
        filter_grayscale (bool): If True, skip non-thermal (RGB/composite) images.
        max_images_per_group (int): Hard cap on how many frames to keep from any one source
            sequence. Default 30. This prevents a dominant video
            (e.g. a single 324-frame DJI flight) from either flooding
            the test set or consuming all training data.

            Frames are kept at evenly-spaced intervals rather than taking
            the first N, so the kept frames represent the sequence
            uniformly: frame 1, 12, 23, ... for a 324-frame cap-to-30.

            Set to 0 or None to disable the cap (not recommended when
            one sequence contains >20% of all images).
        pin_policy (PinPolicy, optional): Rules deciding which groups are forced into train (herd
            density, target/background thermal inversion). Computed from
            images and labels before the split, never from results -- see
            data/pin_policy.py. Defaults to the standard thresholds.
        class_policy (ClassPolicy, optional): Applied while writing labels: deer classes are re-emitted as
            class 0, ignored classes are dropped. Defaults to the
            permissive ClassPolicy() (class 0 only is deer), matching
            DeerDataset's own default.
    """
    random.seed(seed)
    policy = class_policy or ClassPolicy()

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

    src_images = Path(images_dir)
    src_labels = Path(labels_dir)
    dst = Path(output_dir)

    all_images = sorted(
        p for p in src_images.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not all_images:
        raise ValueError(f"No images found in '{src_images}'")

    # Record the RAW source listing (before filtering) -- this is what
    # we compare against next time to decide if a re-split is needed.
    raw_image_names = sorted(p.name for p in all_images)

    if filter_grayscale:
        kept, skipped = [], []
        for img_path in all_images:
            if is_grayscale_image(img_path):
                kept.append(img_path)
            else:
                skipped.append(img_path)
        if skipped:
            print(f"Filtered out {len(skipped)} non-grayscale image(s):")
            for p in skipped[:10]:
                print(f"    {p.name}")
            if len(skipped) > 10:
                print(f"    ... and {len(skipped) - 10} more")
        all_images = kept

    # ── Group images by source sequence ───────────────────────────────
    groups: dict[str, list[Path]] = defaultdict(list)
    for img_path in all_images:
        groups[extract_group_key(img_path.name)].append(img_path)

    # ── Cap oversized groups ───────────────────────────────────────────
    # Pick frames at evenly-spaced intervals rather than taking the
    # first N, so the kept frames represent the whole sequence uniformly.
    if max_images_per_group:
        n_capped = 0
        for key in list(groups.keys()):
            imgs = groups[key]
            if len(imgs) > max_images_per_group:
                indices = [
                    round(i * (len(imgs) - 1) / (max_images_per_group - 1))
                    for i in range(max_images_per_group)
                ]
                groups[key] = [imgs[i] for i in indices]
                n_capped += 1
        if n_capped:
            total_after = sum(len(v) for v in groups.values())
            print(f"Capped {n_capped} group(s) to max {max_images_per_group} "
                  f"images each (evenly spaced). Images after cap: {total_after}")

    group_keys = list(groups.keys())
    random.shuffle(group_keys)

    n_groups = len(group_keys)
    total_after_cap = sum(len(groups[k]) for k in group_keys)
    print(f"Grouped {total_after_cap} images into {n_groups} source sequences.")
    largest = max(groups.values(), key=len)
    if len(largest) > total_after_cap * 0.3:
        print(f"  NOTE: one group still has {len(largest)} images "
              f"({100*len(largest)/total_after_cap:.0f}% of the dataset) "
              f"after capping -- consider lowering max_images_per_group.")

    # ── Assign whole groups to splits, filling by image count ─────────
    # Use the post-cap total, not the original len(all_images), so
    # the split fractions reflect what will actually be copied.
    total_capped = sum(len(groups[k]) for k in group_keys)
    target_test  = total_capped * test_split
    target_val   = total_capped * val_split

    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    test_count = val_count = 0

    # Pinning is decided from the post-cap group contents -- the images
    # that will actually be split -- so the measured density is the one
    # a test group would really have.
    pin = pin_policy or PinPolicy()
    print("Measuring group density and target/background contrast ...")
    group_stats = compute_group_stats(groups, src_labels, policy)
    pinned_reasons = select_pinned(group_stats, pin)
    pinned = set(pinned_reasons)

    n_pinned_images = sum(len(groups[k]) for k in pinned)
    print(f"Pinned to train by rule ({len(pinned)} groups, "
          f"{n_pinned_images} images; density >= {pin.density_threshold}/frame "
          f"or contrast < {pin.contrast_threshold}):")
    for key in sorted(pinned_reasons):
        print(f"    {key:<48} {pinned_reasons[key]}")
    exempt_present = [k for k in pin.manual_exempt if k in groups]
    if exempt_present:
        print(f"  Manually exempt (eligible for val/test by decision): "
              f"{sorted(exempt_present)}")

    for key in group_keys:
        imgs = groups[key]
        if key in pinned:
            splits["train"].extend(imgs)
        elif test_count < target_test:
            splits["test"].extend(imgs)
            test_count += len(imgs)
        elif val_count < target_val:
            splits["val"].extend(imgs)
            val_count += len(imgs)
        else:
            splits["train"].extend(imgs)

    # Remove the previous split folders entirely before copying.
    # Copying over existing folders left every file from earlier
    # splits in place -- after several dataset merges + re-splits the
    # folders overlapped (142 images sat in BOTH train and test, July
    # 2026), silently training the model on part of its own test set.
    for split_name in splits:
        split_dir = dst / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)

    counts = {}

    for split_name, image_list in splits.items():
        dst_img = dst / split_name / "images"
        dst_lbl = dst / split_name / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        n_boxes = n_dropped = n_background = 0
        for img_path in image_list:
            shutil.copy2(img_path, dst_img / img_path.name)
            kept, dropped = _write_resolved_label(
                src_labels / (img_path.stem + ".txt"),
                dst_lbl / (img_path.stem + ".txt"),
                policy,
            )
            n_boxes += kept
            n_dropped += dropped
            n_background += (kept == 0)

        counts[split_name] = len(image_list)
        print(f"  {split_name:6s}: {len(image_list)} images "
              f"({n_boxes} deer boxes, {n_background} background, "
              f"{n_dropped} non-deer dropped) -> {dst / split_name}")

    _assert_eval_splits_are_representative(splits, groups, group_stats, pin)

    _write_manifest(output_dir, raw_image_names, filter_grayscale, counts,
                    policy_fingerprint(policy),
                    {"max_images_per_group": max_images_per_group,
                     "val_split": val_split, "test_split": test_split},
                    {"density_threshold": pin.density_threshold,
                     "contrast_threshold": pin.contrast_threshold,
                     "pinned_groups": sorted(pinned),
                     "pin_reasons": pinned_reasons,
                     "manual_exempt": sorted(pin.manual_exempt)})

    return counts


def _assert_eval_splits_are_representative(splits, groups, group_stats,
                                           pin: PinPolicy) -> None:
    """
    Fail loudly if a group that violates the pin rules reached val or
    test. This is the check that would have caught a 12-boxes/frame
    herd sitting in test: the rules are only worth anything if the
    split is verified against them afterwards, not merely filtered by
    them beforehand.

    Manually exempt groups are allowed through by decision, but they
    are announced so their presence is never a surprise when reading
    the per-group evaluation table.
    """
    group_of = {path: key for key, paths in groups.items() for path in paths}
    problems, exempt_in_eval = [], []

    for split_name in ("val", "test"):
        for key in {group_of[p] for p in splits[split_name]}:
            reasons = pin.violates(group_stats[key])
            if not reasons:
                continue
            if key in pin.manual_exempt:
                exempt_in_eval.append(f"{key} in {split_name} ({', '.join(reasons)})")
            else:
                problems.append(f"{key} in {split_name}: {', '.join(reasons)}")

    if exempt_in_eval:
        print(f"  NOTE: manually exempt group(s) in an evaluation split -- "
              f"expect them in the per-group table: {exempt_in_eval}")
    if problems:
        raise AssertionError(
            "Groups violating the pin rules reached an evaluation split, "
            "which means the split does not match the stated criterion:\n  "
            + "\n  ".join(problems))


def policy_fingerprint(policy: ClassPolicy) -> dict:
    """
    Canonical, comparable record of a ClassPolicy.

    The split now BAKES the policy into its label files, so a stale
    split can silently contradict the config. Recording this in the
    manifest lets needs_resplit() notice a policy edit and rebuild,
    the same way it reacts to added images or edited pinned groups.
    """
    return {
        "deer_class_ids": sorted(policy.deer_class_ids),
        "ignore_class_ids": sorted(policy.ignore_class_ids),
        "output_class": DEER_OUTPUT_CLASS,
    }


def _write_manifest(
    output_dir: str,
    raw_image_names: list[str],
    filter_grayscale: bool,
    counts: dict[str, int],
    class_policy: dict,
    split_settings: dict,
    pin_policy: dict,
) -> None:
    """
    Record what the source dataset looked like at split time, so a
    future call can tell whether the source has changed since.
    """
    manifest = {
        "source_image_count": len(raw_image_names),
        "source_image_names": raw_image_names,
        "filter_grayscale": filter_grayscale,
        "split_counts": counts,
        "class_policy": class_policy,
        # The pin criterion and what it selected. This is the evidence
        # that groups were excluded from evaluation by a rule fixed in
        # advance, not chosen after seeing results.
        "pin_policy": pin_policy,
        # Every remaining knob that shapes the split. Recorded so
        # needs_resplit() can react to a change: max_images_per_group
        # was edited once while the manifest ignored it, and the split
        # silently kept the old cap.
        "split_settings": split_settings,
    }
    path = Path(output_dir) / MANIFEST_FILENAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_split_manifest(output_dir: str) -> dict | None:
    """
    Read the manifest written by split_dataset(), or None if it
    doesn't exist (e.g. a split created before this feature existed,
    or output_dir was never split).
    """
    path = Path(output_dir) / MANIFEST_FILENAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
