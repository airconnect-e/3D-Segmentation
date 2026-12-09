"""Thin a COLMAP dense workspace to every Nth reference, with sources that exist.

Video frames overlap so heavily that PatchMatch can skip most of them as
reference views. Thinning only the reference lines of patch-match.cfg is not
enough when geometric consistency is on: each reference keeps ``__auto__``
sources chosen from *all* frames, the geometric pass then reads the
photometric depth map of every source, and the ones that were never
references have none. COLMAP 4.1 crashes on the first missing map.

This rewrites patch-match.cfg with explicit source lists drawn only from the
kept references, ranked as COLMAP's own selection does: by sparse points the
two views share at a usable triangulation angle. fusion.cfg gets the same
references. The originals are kept as ``*.full`` and always read from, so the
reference choice is identical across reruns and already-computed depth maps
stay valid.

A uniform stride starves whatever the operator filmed briefly or from afar:
a second object seen in 60 frames keeps only 20 references while the main
one keeps hundreds. ``--min-views`` adds references back, greedily, from the
frames that see the most sparse points still covered by fewer than that many
references. Stride references are kept as they are, so rerunning PatchMatch
only computes the added views.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colmap_model import read_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="image_undistorter output holding sparse/ and stereo/.")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--num-sources", type=int, default=12)
    parser.add_argument("--min-angle-deg", type=float, default=2.0,
                        help="Shared points seen at a narrower angle do not count.")
    parser.add_argument("--min-views", type=int, default=0,
                        help="Add references until each cell of sparse points is seen by this "
                             "many (or by every frame that sees it); zero disables.")
    parser.add_argument("--cell-size", type=float, default=0.0,
                        help="Coverage cell edge in model units; zero uses 5%% of the median "
                             "camera-to-point distance.")
    parser.add_argument("--min-gain", type=int, default=20,
                        help="Stop adding references once the best one would raise "
                             "fewer under-covered cells than this.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report the selection without writing the configs.")
    args = parser.parse_args()
    if args.stride < 1 or args.num_sources < 1:
        parser.error("--stride and --num-sources must be positive")
    if args.min_views < 0 or args.min_gain < 1:
        parser.error("--min-views must be non-negative and --min-gain positive")
    return args


def read_tracks(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """XYZ and observing image ids of every point in points3D.bin."""
    xyz, tracks = [], []
    with path.open("rb") as handle:
        (count,) = struct.unpack("<Q", handle.read(8))
        for _ in range(count):
            values = struct.unpack("<Q3d3Bd", handle.read(43))
            (length,) = struct.unpack("<Q", handle.read(8))
            elements = np.frombuffer(handle.read(8 * length), dtype="<i4").reshape(-1, 2)
            xyz.append(values[1:4])
            tracks.append(elements[:, 0].copy())
    return np.asarray(xyz), tracks


def add_coverage_refs(
    kept: set[int], candidates: set[int], cell_of_point: np.ndarray, tracks: list[np.ndarray],
    min_views: int, min_gain: int,
) -> list[int]:
    """Candidate image ids that lift the most cells to ``min_views`` references, in pick order.

    A cell counts as seen by an image when the image observes any sparse point
    in it. Single points are too fine for video: a track spans a few
    neighbouring frames, so a stride leaves most points short of references
    even where the surface is covered many times over.
    """
    cells = int(cell_of_point.max()) + 1
    cell = np.concatenate([np.full(len(track), c) for c, track in zip(cell_of_point, tracks)])
    image = np.concatenate(tracks).astype(np.int64)
    base = max(int(image.max()), *kept, *candidates) + 1
    pairs = np.unique(cell * base + image)  # one observation per (cell, image)
    cell, image = pairs // base, pairs % base
    is_kept = np.zeros(base, dtype=bool)
    is_kept[list(kept)] = True
    is_candidate = np.zeros_like(is_kept)
    is_candidate[list(candidates)] = True
    target = np.minimum(min_views, np.bincount(cell, minlength=cells))
    seen = np.bincount(cell, weights=is_kept[image], minlength=cells)
    order = np.argsort(image, kind="stable")
    starts = np.searchsorted(image[order], np.arange(base + 1))
    added = []
    while True:
        short = (seen < target)[cell] & is_candidate[image]
        gains = np.bincount(image, weights=short, minlength=base)
        best = int(gains.argmax())
        if gains[best] < min_gain:
            return added
        added.append(best)
        is_candidate[best] = False
        seen[cell[order[starts[best]:starts[best + 1]]]] += 1


def main() -> None:
    args = parse_args()
    stereo = args.workspace / "stereo"
    patch_cfg = stereo / "patch-match.cfg"
    fusion_cfg = stereo / "fusion.cfg"
    for cfg in (patch_cfg, fusion_cfg):
        backup = cfg.with_name(cfg.name + ".full")
        if not backup.exists():
            shutil.copyfile(cfg, backup)
    lines = patch_cfg.with_name(patch_cfg.name + ".full").read_text(encoding="utf-8").splitlines()
    if len(lines) % 2:
        raise RuntimeError(f"{patch_cfg}.full has an odd line count ({len(lines)})")
    all_refs = lines[0::2]
    refs = all_refs[:: args.stride]

    frames = {frame.id: frame for frame in read_frames(args.workspace / "sparse" / "images.bin")}
    id_by_name = {frame.name: frame.id for frame in frames.values()}
    missing = [name for name in refs if name not in id_by_name]
    if missing:
        raise RuntimeError(f"{len(missing)} references are not in the sparse model, e.g. {missing[0]}")
    kept = {id_by_name[name] for name in refs}
    xyz, tracks = read_tracks(args.workspace / "sparse" / "points3D.bin")
    if args.min_views:
        candidates = {id_by_name[name] for name in all_refs if name in id_by_name} - kept
        cell_size = args.cell_size
        if cell_size <= 0:
            sample = np.linspace(0, len(tracks) - 1, min(len(tracks), 20_000)).astype(int)
            depths = [np.linalg.norm(frames[int(tracks[i][0])].center - xyz[i]) for i in sample]
            cell_size = 0.05 * float(np.median(depths))
        _, cell_of_point = np.unique(np.floor(xyz / cell_size).astype(np.int64), axis=0,
                                     return_inverse=True)
        added = add_coverage_refs(kept, candidates, cell_of_point.ravel(), tracks,
                                  args.min_views, args.min_gain)
        kept |= set(added)
        refs = [name for name in all_refs if name in id_by_name and id_by_name[name] in kept]
        videos: dict[str, int] = defaultdict(int)
        for image_id in added:
            videos[frames[image_id].name.split("_")[0]] += 1
        print(f"Coverage: added {len(added)} references for {args.min_views} views per "
              f"{cell_size:.3g}-unit cell "
              f"(by name prefix: {dict(sorted(videos.items()))})", flush=True)
    centres = {image_id: frames[image_id].center for image_id in kept}

    min_cos = np.cos(np.radians(args.min_angle_deg))
    shared: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for point, track in zip(xyz, tracks):
        views = sorted({int(i) for i in track if int(i) in kept})
        if len(views) < 2:
            continue
        rays = np.array([centres[i] - point for i in views])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        cosine = rays @ rays.T
        for a in range(len(views)):
            for b in range(a + 1, len(views)):
                if cosine[a, b] <= min_cos:
                    shared[views[a]][views[b]] += 1
                    shared[views[b]][views[a]] += 1

    out_lines, empty, counts = [], 0, []
    for name in refs:
        ranked = sorted(shared[id_by_name[name]].items(), key=lambda item: -item[1])
        sources = [frames[image_id].name for image_id, _ in ranked[: args.num_sources]]
        if not sources:
            # A reference nobody overlaps cannot be matched; drop it rather
            # than hand PatchMatch an empty source list.
            empty += 1
            continue
        counts.append(len(sources))
        out_lines += [name, ", ".join(sources)]
    if not args.dry_run:
        patch_cfg.write_text("\n".join(out_lines) + "\n", encoding="ascii")
        fusion_cfg.write_text("\n".join(out_lines[0::2]) + "\n", encoding="ascii")
    print(
        f"References: {len(all_refs)} -> {len(refs) - empty} at stride {args.stride} "
        f"({empty} without overlap dropped); sources per reference "
        f"min {min(counts)}, median {int(np.median(counts))}, max {max(counts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
