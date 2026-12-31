"""Shared command-line paths for the orchard image experiments."""

import argparse
from itertools import count
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
TEST_IMAGES = ROOT / "mango/downloadfiles1/archive/data/shixunfiles/3a2b8256a18499c8b84a46b04cc63d8c_1705368625397"
TRAIN_IMAGES = ROOT / "mango/downloadfiles/archive/data/shixunfiles/f38d473718e2aefcd940898e643fd0cd_1704251553388"


def batch_paths(script, *, include_train=False):
    """Reserve a fresh directory. Never merge experiments or replace previous results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=TEST_IMAGES, help="Directory of test images")
    parser.add_argument("--output", type=Path, help="New directory (defaults to runs/<script>-NNN)")
    if include_train:
        parser.add_argument("--train", type=Path, default=TRAIN_IMAGES, help="Directory of training images")
    args = parser.parse_args()
    for path in [args.input] + ([args.train] if include_train else []):
        if not path.is_dir():
            parser.error(f"Input directory does not exist: {path}")
        if not any(p.is_file() and p.suffix.lower() in {".png", ".jpeg", ".jpg"} for p in path.iterdir()):
            parser.error(f"No PNG or JPEG images in {path}")

    if args.output is None:
        for number in count(1):
            args.output = Path("runs") / f"{Path(script).stem}-{number:03d}"
            try:
                args.output.mkdir(parents=True)
            except FileExistsError:
                continue
            break
    else:
        try:
            args.output.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Output already exists, choose a new directory: {args.output}")
    print(f"Output directory: {args.output.resolve()}")
    return args


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")
