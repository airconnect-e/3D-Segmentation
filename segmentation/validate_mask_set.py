"""Validate that per-image model masks are complete and image-aligned."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--mask-extension", default=".png")
    args = parser.parse_args()

    images = sorted(path for path in args.images.glob("*") if path.is_file())
    if not images:
        raise FileNotFoundError(f"No images found in {args.images}")
    problems: list[str] = []
    expected = set()
    for image_path in images:
        mask_path = args.masks / f"{image_path.stem}{args.mask_extension}"
        expected.add(mask_path.name)
        if not mask_path.exists():
            problems.append(f"missing: {mask_path.name}")
            continue
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                problems.append(f"size mismatch: {mask_path.name} is {mask.size}, expected {image.size}")

    extras = sorted(path.name for path in args.masks.glob(f"*{args.mask_extension}") if path.name not in expected)
    print(f"images: {len(images)}, matching masks: {len(images) - sum(p.startswith('missing:') for p in problems)}, extras: {len(extras)}")
    for problem in problems[:20]:
        print(problem)
    for extra in extras[:20]:
        print(f"extra: {extra}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
