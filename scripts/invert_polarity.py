"""
scripts/invert_polarity.py
----------------------------
Invert "black-hot" thermal images to the "white-hot" convention used
by the rest of your merged dataset.

Why this matters
-----------------
"Black-hot" and "white-hot" are the two standard FLIR/thermal display
palettes for the exact same physical sensor data -- in black-hot,
hotter = darker; in white-hot, hotter = brighter. They are related by
a simple pixel-wise inversion:

    white_hot_pixel = 255 - black_hot_pixel

If you merge black-hot and white-hot images together WITHOUT
inverting one of them first, the network has to learn that deer are
sometimes bright blobs and sometimes dark blobs on the same kind of
background -- a harder, contradictory pattern to fit than if every
image used the same brightness-to-temperature convention. Inverting
the minority-polarity images before merging removes that confound and
gives you the data for free instead of discarding it.

This script only touches pixel values -- bounding box positions are
unaffected by inversion, so copy the matching label files separately
with the same filenames (they don't need any changes).

Usage
-----
    python scripts/invert_polarity.py <images_dir> <output_dir>

Then copy labels_dir's .txt files (unchanged) into a folder next to
output_dir with matching filenames, same as any other source dataset.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def invert_image(image_path: Path, output_path: Path) -> None:
    """Invert one image's pixel values (255 - value) and save it."""
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    inverted = 255 - arr
    Image.fromarray(inverted.astype(np.uint8)).save(output_path)


def invert_directory(images_dir: str, output_dir: str) -> int:
    """
    Invert every image in images_dir, saving results to output_dir
    under the same filenames.

    Returns:
        int: Number of images inverted.
    """
    src = Path(images_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in sorted(src.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        invert_image(img_path, dst / img_path.name)
        count += 1

    print(f"Inverted {count} images -> {output_dir}")
    print("Labels are unaffected by inversion -- copy the matching .txt")
    print("files (unchanged) alongside these images before merging.")
    return count


def main():
    """Invert every black-hot image in a folder to white-hot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images_dir", help="Folder of black-hot thermal images")
    parser.add_argument("output_dir", help="Where to save inverted (white-hot) images")
    args = parser.parse_args()
    invert_directory(args.images_dir, args.output_dir)


if __name__ == "__main__":
    main()
