"""Run a trained Ultralytics YOLO segmentation checkpoint over a COLMAP image set."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="Prediction directory; labels are written to OUTPUT/labels")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default="cpu", help="Use 0 for the first CUDA GPU, or cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    if not args.images.is_dir():
        raise NotADirectoryError(args.images)
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.output} already has results; use --overwrite to reuse it")

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Install Ultralytics first: python -m pip install ultralytics") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    model.predict(
        source=args.images,
        imgsz=args.imgsz,
        conf=args.confidence,
        device=args.device,
        save=False,
        save_txt=True,
        # Ultralytics prepends its default runs/segment directory to relative
        # project paths.  Resolve it so OUTPUT is honoured exactly.
        project=args.output.parent.resolve(),
        name=args.output.name,
        exist_ok=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
