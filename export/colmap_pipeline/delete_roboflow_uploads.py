"""Delete only the Roboflow image IDs recorded by a specific upload state file."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


def read_target_ids(state_file: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    with state_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            image_id = record.get("roboflow_id")
            if (
                record.get("status") in {"uploaded", "duplicate"}
                and image_id
                and image_id not in seen
            ):
                seen.add(image_id)
                ids.append(str(image_id))
    return ids


def save_audit(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--state-file", type=Path, required=True)
    parser.add_argument("--audit-file", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY is not set")

    state_file = args.state_file.resolve()
    audit_file = args.audit_file.resolve()
    target_ids = read_target_ids(state_file)
    if len(target_ids) != args.expected_count:
        raise RuntimeError(
            f"Refusing deletion: expected exactly {args.expected_count} IDs, found {len(target_ids)}"
        )

    deleted: set[str] = set()
    absent: set[str] = set()
    if audit_file.exists():
        previous = json.loads(audit_file.read_text(encoding="utf-8"))
        deleted.update(previous.get("deleted_ids", []))
        absent.update(previous.get("absent_ids", []))
    pending = [
        image_id
        for image_id in target_ids
        if image_id not in deleted and image_id not in absent
    ]

    endpoint = f"https://api.roboflow.com/{args.workspace}/{args.project}/images"
    print(
        f"Deleting only recorded upload IDs from {args.workspace}/{args.project}: "
        f"targets={len(target_ids)}, already_deleted={len(deleted)}, pending={len(pending)}",
        flush=True,
    )
    for offset in range(0, len(pending), args.batch_size):
        batch = pending[offset : offset + args.batch_size]
        response = None
        for attempt in range(args.retries + 1):
            response = requests.delete(
                endpoint,
                params={"api_key": api_key},
                json={"images": batch},
                timeout=90,
            )
            if response.status_code in {200, 204}:
                break
            if attempt < args.retries and response.status_code in {408, 429, 500, 502, 503, 504}:
                time.sleep(min(2**attempt, 15))
                continue
            # Roboflow can finish removing queued sources asynchronously after
            # returning success for an earlier batch.  In that case a retry of
            # the remaining recorded IDs returns HTTP 400 and explicitly says
            # that the project has zero dataset sources.  Record those IDs as
            # absent instead of falsely claiming another successful deletion.
            if (
                response.status_code == 400
                and "total dataset sources (0)" in response.text.lower()
            ):
                absent.update(batch)
                audit = {
                    "workspace": args.workspace,
                    "project": args.project,
                    "source_state_file": str(state_file),
                    "expected_count": args.expected_count,
                    "deleted_count": len(deleted),
                    "absent_count": len(absent),
                    "removed_or_absent_count": len(deleted | absent),
                    "deleted_ids": sorted(deleted),
                    "absent_ids": sorted(absent),
                    "server_evidence": "Roboflow reported total dataset sources (0)",
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                save_audit(audit_file, audit)
                print(
                    f"Roboflow reports zero dataset sources; marked "
                    f"{len(absent)} remaining recorded IDs as already absent.",
                    flush=True,
                )
                response = None
                break
            raise RuntimeError(
                f"Roboflow deletion failed: HTTP {response.status_code}; "
                f"response={response.text[:500]}"
            )
        if response is None:
            continue
        deleted.update(batch)
        audit = {
            "workspace": args.workspace,
            "project": args.project,
            "source_state_file": str(state_file),
            "expected_count": args.expected_count,
            "deleted_count": len(deleted),
            "absent_count": len(absent),
            "removed_or_absent_count": len(deleted | absent),
            "deleted_ids": sorted(deleted),
            "absent_ids": sorted(absent),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_audit(audit_file, audit)
        print(f"Deleted {len(deleted)}/{len(target_ids)} recorded images", flush=True)

    print(
        f"Finished: deleted={len(deleted)}, absent={len(absent)}, "
        f"removed_or_absent={len(deleted | absent)}/{len(target_ids)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
