"""Convert Ultralytics YOLO segmentation TXT polygons into standard mask PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_class_list(raw: str) -> set[int]:
    if not raw:
        return set()
    return {int(value.strip()) for value in raw.split(",") if value.strip()}


def load_model_class_ids(model_path: Path | None) -> set[int] | None:
    if model_path is None:
        return None
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Ultralytics is required when using --model") from exc
    model = YOLO(str(model_path))
    names = model.model.names
    if isinstance(names, dict):
        return set(names.keys())
    return set(range(len(names)))


def parse_polygon(line: str) -> tuple[int, list[tuple[float, float]]] | None:
    values = line.split()
    if len(values) < 7:
        return None
    class_id = int(float(values[0]))
    coords = [float(value) for value in values[1:]]
    # Ultralytics adds confidence as a final field when save_conf=True.
    if len(coords) % 2:
        coords.pop()
    if len(coords) < 6:
        return None
    return class_id, list(zip(coords[0::2], coords[1::2]))


def save_u16_mask(values: np.ndarray, path: Path) -> None:
    Image.fromarray(values.astype(np.uint16), mode="I;16").save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path,
                        help="Ultralytics predict/labels directory containing one .txt per image")
    parser.add_argument("--semantic-output", required=True, type=Path)
    parser.add_argument("--instance-output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=None, help="YOLO model file used for inference (for class filter)")
    parser.add_argument("--allowed-classes", default="", help="Comma-separated class IDs to keep (optional, overrides --model if set)")
    parser.add_argument("--class-offset", type=int, default=1,
                        help="Added to each YOLO class ID; default reserves 0 for background")
    args = parser.parse_args()
    if args.class_offset < 0:
        raise ValueError("class-offset must be non-negative")

    image_paths = sorted(path for path in args.images.iterdir() if path.is_file())
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.images}")
    args.semantic_output.mkdir(parents=True, exist_ok=True)
    args.instance_output.mkdir(parents=True, exist_ok=True)
    allowed = parse_class_list(args.allowed_classes)
    model_allowed = load_model_class_ids(args.model)
    if args.allowed_classes:
        pass
    elif model_allowed is not None:
        allowed = model_allowed
    total_instances = 0

    for image_path in image_paths:
        with Image.open(image_path) as image:
            width, height = image.size
        semantic = np.zeros((height, width), dtype=np.uint16)
        instances = np.zeros((height, width), dtype=np.uint16)
        label_path = args.labels / f"{image_path.stem}.txt"
        instance_id = 0
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parsed = parse_polygon(line)
                if parsed is None:
                    continue
                class_id, normalized_polygon = parsed
                if allowed and class_id not in allowed:
                    continue
                instance_id += 1
                if instance_id > np.iinfo(np.uint16).max:
                    raise ValueError(f"Too many instances in {image_path.name}")
                polygon = [(round(x * (width - 1)), round(y * (height - 1))) for x, y in normalized_polygon]
                region = Image.new("1", (width, height), 0)
                ImageDraw.Draw(region).polygon(polygon, fill=1)
                mask = np.asarray(region, dtype=bool)
                semantic[mask] = class_id + args.class_offset
                instances[mask] = instance_id
        save_u16_mask(semantic, args.semantic_output / f"{image_path.stem}.png")
        save_u16_mask(instances, args.instance_output / f"{image_path.stem}.png")
        total_instances += instance_id

    print(f"converted {len(image_paths)} images and {total_instances} YOLO instances")


if __name__ == "__main__":
    main()
