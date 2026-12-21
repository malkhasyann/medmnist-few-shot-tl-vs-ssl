"""Downloads MedMNIST datasets as .npz files and checks them.

Usage:
    python data/download.py --out_dir /content/drive/MyDrive/diploma/data   # Colab → Drive
    python data/download.py --out_dir data                                  # laptop
"""
import argparse
import os

import numpy as np
import medmnist
from medmnist import INFO

SPLITS = ("train", "val", "test")


def download(flag: str, size: int, out_dir: str) -> str:
    """Downloads <flag>_<size>.npz into out_dir (skipped if it is already there and intact)."""
    dataset_class = getattr(medmnist, INFO[flag]["python_class"])   # e.g. "pathmnist" → PathMNIST
    dataset_class(split="train", download=True, size=size, root=out_dir)  # fetches the whole file
    suffix = "" if size == 28 else f"_{size}"   # medmnist names the 28-px file "<flag>.npz"
    return os.path.join(out_dir, f"{flag}{suffix}.npz")


def check(path: str, flag: str, size: int) -> None:
    """Compares the file with the official MedMNIST numbers and prints a summary."""
    info = INFO[flag]
    with np.load(path) as f:
        print(f"\n{flag} ({len(info['label'])} classes): {path}")
        for split in SPLITS:
            images, labels = f[f"{split}_images"], f[f"{split}_labels"]
            expected = info["n_samples"][split]
            assert len(images) == expected, f"{split}: {len(images)} images, expected {expected}"
            assert images.shape[1:] == (size, size, 3), f"{split}: unexpected shape {images.shape}"
            counts = np.bincount(labels.ravel(), minlength=len(info["label"]))
            print(f"  {split:5s} {len(images):6d} images, per class: {counts.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default="data", help="folder for the .npz files")
    parser.add_argument("--size", type=int, default=64, choices=[28, 64, 128, 224])
    parser.add_argument("--datasets", nargs="+", default=["pathmnist", "bloodmnist", "dermamnist"])
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)   # medmnist requires the folder to exist
    for flag in args.datasets:
        path = download(flag, args.size, args.out_dir)
        check(path, flag, args.size)
    print("\nAll datasets downloaded and checked.")


if __name__ == "__main__":
    main()