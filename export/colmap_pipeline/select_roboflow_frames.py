"""Select one sharp, representative frame per time window for annotation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-images", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    args = parser.parse_args()

    if args.interval_seconds <= 0:
        raise ValueError("--interval-seconds must be greater than zero")

    manifest = args.manifest.resolve()
    source_images = args.source_images.resolve()
    output_dir = args.output_dir.resolve()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    if any(images_dir.iterdir()):
        raise RuntimeError(f"Output directory must be empty: {images_dir}")

    buckets: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    with manifest.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            timestamp = float(row["timestamp_seconds"])
            bucket = int(timestamp / args.interval_seconds)
            buckets[(row["source_video"], bucket)].append(row)

    selected: list[dict[str, str]] = []
    for key in sorted(buckets):
        # The 10 fps extraction already chooses the sharpest decoded frame per
        # 0.1 s window. Choose the sharpest of those candidates for each final
        # annotation interval.
        selected.append(max(buckets[key], key=lambda row: float(row["sharpness"])))

    for row in selected:
        source = source_images / row["image"]
        destination = images_dir / row["image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    output_manifest = output_dir / "frames_manifest.csv"
    with output_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)

    per_video: dict[str, int] = defaultdict(int)
    for row in selected:
        per_video[row["source_video"]] += 1
    summary = {
        "selection": "sharpest frame per fixed time interval",
        "source_manifest": str(manifest),
        "source_images": str(source_images),
        "output_dir": str(images_dir),
        "interval_seconds": args.interval_seconds,
        "effective_fps": 1.0 / args.interval_seconds,
        "total_selected_frames": len(selected),
        "per_video": dict(sorted(per_video.items())),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "selection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
