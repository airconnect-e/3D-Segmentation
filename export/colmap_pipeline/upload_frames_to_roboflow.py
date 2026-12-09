"""Upload a completed image extraction to Roboflow with retry and resume."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from roboflow import Roboflow


def load_completed(state_file: Path) -> set[str]:
    completed: set[str] = set()
    if not state_file.exists():
        return completed
    with state_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") in {"uploaded", "duplicate"}:
                completed.add(str(record.get("image", "")))
    return completed


def append_record(state_file: Path, record: dict[str, Any]) -> None:
    with state_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def wait_for_extraction(marker: Path, timeout_hours: float, poll_seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_hours * 3600.0
    while not marker.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Extraction marker did not appear within {timeout_hours} hours: {marker}")
        print(f"Waiting for completed extraction marker: {marker}", flush=True)
        time.sleep(poll_seconds)
    return json.loads(marker.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--completion-marker", type=Path, required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--batch-name", required=True)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="train")
    parser.add_argument("--tag", action="append", dest="tags")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--summary-file", type=Path, required=True)
    parser.add_argument("--wait-timeout-hours", type=float, default=24.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY is not set")

    extraction = wait_for_extraction(
        args.completion_marker.resolve(),
        args.wait_timeout_hours,
        args.poll_seconds,
    )
    images_dir = args.images_dir.resolve()
    images = sorted(images_dir.glob("*.png"))
    expected = int(extraction.get("total_selected_frames", 0))
    if expected <= 0 or len(images) != expected:
        raise RuntimeError(
            f"Extraction is inconsistent: marker expects {expected} images, found {len(images)} in {images_dir}"
        )

    state_file = args.state_file.resolve()
    state_file.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(state_file)
    pending = [path for path in images if path.name not in completed]
    print(
        f"Roboflow destination: {args.workspace}/{args.project}; batch={args.batch_name}; "
        f"total={len(images)}, already_done={len(completed)}, pending={len(pending)}",
        flush=True,
    )
    if not pending:
        print("Nothing to upload; every image is already recorded as complete.", flush=True)
        return

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)

    def upload_one(path: Path) -> dict[str, Any]:
        result = project.single_upload(
            image_path=str(path),
            split=args.split,
            num_retry_uploads=args.retries,
            batch_name=args.batch_name,
            tag_names=args.tags or ["project-unique", "colmap-source"],
        )
        image_result = result.get("image") or {}
        if not image_result:
            raise RuntimeError("Roboflow returned no image result")
        duplicate = bool(image_result.get("duplicate", False))
        return {
            "image": path.name,
            "status": "duplicate" if duplicate else "uploaded",
            "roboflow_id": image_result.get("id"),
            "upload_seconds": result.get("upload_time"),
            "retry_attempts": result.get("upload_retry_attempts", 0),
        }

    uploaded = 0
    duplicates = 0
    failed = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(upload_one, path): path for path in pending}
        for done_index, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            try:
                record = future.result()
                if record["status"] == "duplicate":
                    duplicates += 1
                else:
                    uploaded += 1
            except Exception as exc:  # Keep the remaining uploads running.
                failed += 1
                record = {
                    "image": path.name,
                    "status": "failed",
                    "error": str(exc)[:1000],
                }
            append_record(state_file, record)
            if done_index % 25 == 0 or done_index == len(pending):
                elapsed = max(time.monotonic() - started, 0.001)
                print(
                    f"Upload progress {done_index}/{len(pending)} "
                    f"({done_index / elapsed:.2f} images/s); uploaded={uploaded}, "
                    f"duplicates={duplicates}, failed={failed}",
                    flush=True,
                )

    summary = {
        "workspace": args.workspace,
        "project": args.project,
        "batch_name": args.batch_name,
        "split": args.split,
        "total_images": len(images),
        "previously_completed": len(completed),
        "uploaded_this_run": uploaded,
        "duplicates_this_run": duplicates,
        "failed_this_run": failed,
        "state_file": str(state_file),
    }
    args.summary_file.resolve().write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if failed:
        raise RuntimeError(f"{failed} uploads failed; rerun to retry only failed images")


if __name__ == "__main__":
    main()
