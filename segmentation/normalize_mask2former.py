"""Normalise Mask2Former semantic logits or class maps into uint16 PNG masks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def as_class_map(prediction: np.ndarray) -> np.ndarray:
    """Accept HxW class IDs or CxHxW/HxWxC logits and return HxW IDs."""
    if prediction.ndim == 2:
        labels = prediction
    elif prediction.ndim == 3:
        # Class count is normally much smaller than either image dimension.
        if prediction.shape[0] <= prediction.shape[1] and prediction.shape[0] <= prediction.shape[2]:
            labels = prediction.argmax(axis=0)
        else:
            labels = prediction.argmax(axis=-1)
    else:
        raise ValueError(f"Expected HxW labels or 3D logits, got shape {prediction.shape}")
    if labels.min(initial=0) < 0 or labels.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError("Class IDs must fit uint16")
    return labels.astype(np.uint16, copy=False)


def load_prediction(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)
    with Image.open(path) as image:
        values = np.asarray(image)
    if values.ndim == 3:
        raise ValueError(f"{path} is RGB/RGBA; provide raw class IDs, not a coloured visualization")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--class-offset", type=int, default=0)
    args = parser.parse_args()
    if args.class_offset < 0:
        raise ValueError("class-offset must be non-negative")

    image_paths = sorted(path for path in args.images.iterdir() if path.is_file())
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.images}")
    args.output.mkdir(parents=True, exist_ok=True)
    missing = []
    for image_path in image_paths:
        candidates = [args.predictions / f"{image_path.stem}.npy", args.predictions / f"{image_path.stem}.png"]
        prediction_path = next((path for path in candidates if path.exists()), None)
        if prediction_path is None:
            missing.append(image_path.name)
            continue
        labels = as_class_map(load_prediction(prediction_path)).astype(np.uint32) + args.class_offset
        with Image.open(image_path) as image:
            if labels.shape != (image.height, image.width):
                raise ValueError(f"{prediction_path.name} has {labels.shape}; expected {(image.height, image.width)}")
        if labels.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError("class-offset makes IDs exceed uint16")
        Image.fromarray(labels.astype(np.uint16), mode="I;16").save(args.output / f"{image_path.stem}.png")

    print(f"normalised {len(image_paths) - len(missing)}/{len(image_paths)} Mask2Former predictions")
    if missing:
        print("missing:", ", ".join(missing[:20]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
