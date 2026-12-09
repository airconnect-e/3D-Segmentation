"""Crop a COLMAP cloud or mesh to the captured object and drop floating debris.

A capture also reaches the far fence, trees and sky the cameras only glimpsed.
Poisson spends its octree on the full bounding box, so that background costs
the object resolution: crop the fused cloud *before* meshing. After meshing,
run this again on the mesh to drop connected pieces too small to belong to the
object.

The crop is an upright cylinder around the capture's focus. Up starts as the
cameras' mean "up" axis and is refined against the surface normals (see
upright.py). The focus defaults to the point closest, in least squares, to
every camera's optical axis: what the operator kept pointing at.

Run with --report first to see where the surface lies before choosing limits.

Poisson's own trim cuts by sample density, which is relative: a second object
filmed from twice the distance has a quarter of the points and is trimmed
away whole. Mesh with a low trim instead and pass ``--cloud`` with
``--max-gap``: surface farther from every point than that many local point
spacings is a bridge Poisson invented across a hole, and goes.

A cylinder keeps whatever stands near the object: fence, shrubs, the far
edge of the ground. ``--footprint`` adds a polygon in a horizontal frame
centred on the focus: ``a`` is COLMAP's x axis laid flat, ``b`` is up x a.
``--report --report-image top.png`` draws the surface from above on that grid
to read the corners off.

Two cabinets of one make look alike up close, and SfM can register a clip of
one inside the other. ``--exclude`` takes a regex of those image names and
drops the fused points only they saw; the focus and up axis still come from
every camera, so the footprint frame does not move.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colmap_model import read_frames  # noqa: E402
from upright import camera_up, refine_up  # noqa: E402

# Layout of COLMAP's fused.ply, which poisson_mesher reads back.
CLOUD_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
    ("red", "u1"), ("green", "u1"), ("blue", "u1"),
])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="fused.ply point cloud or a triangle mesh PLY.")
    parser.add_argument("--sparse", type=Path, required=True,
                        help="COLMAP model directory with images.bin.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--center", type=float, nargs=3, default=None,
                        help="Focus in COLMAP coordinates; default: least-squares look-at point.")
    parser.add_argument("--radius", type=float, default=0.0,
                        help="Horizontal radius kept around the focus; zero keeps everything.")
    parser.add_argument("--below", type=float, default=float("inf"),
                        help="Distance kept below the focus along the up axis.")
    parser.add_argument("--above", type=float, default=float("inf"),
                        help="Distance kept above the focus along the up axis.")
    parser.add_argument("--footprint", default="",
                        help='Polygon "a,b a,b a,b ..." kept in the horizontal frame (see above).')
    parser.add_argument("--exclude", default="",
                        help="Point cloud only: regex of misregistered image names; drop points "
                             "seen by no other image (reads <input>.vis and the dense model "
                             "in <input dir>/sparse).")
    parser.add_argument("--report-image", type=Path, default=None,
                        help="With --report: write a top view with the footprint grid here.")
    parser.add_argument("--fill-holes", type=float, default=0.0,
                        help="Mesh only: close boundary loops whose bounding sphere has at most "
                             "this radius, in model units; zero disables.")
    parser.add_argument("--min-component", type=float, default=0.01,
                        help="Mesh only: drop connected pieces with fewer faces "
                             "than this fraction of the largest piece.")
    parser.add_argument("--cloud", type=Path, default=None,
                        help="Mesh only: the point cloud the mesh was built from.")
    parser.add_argument("--max-gap", type=float, default=0.0,
                        help="Mesh only, with --cloud: drop vertices farther from the cloud "
                             "than this many point spacings (local, or the median where "
                             "points are denser); zero disables.")
    parser.add_argument("--spacing-cap", type=float, default=4.0,
                        help="With --max-gap: local spacing counts as at most this many "
                             "median spacings. Points sparser than that are scattered "
                             "samples Poisson bridged into blobs, not a surface.")
    parser.add_argument("--report", action="store_true",
                        help="Print the surface distribution around the focus and exit.")
    args = parser.parse_args()
    if not args.report and args.output is None:
        parser.error("--output is required unless --report is given")
    if args.output is not None and args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.max_gap > 0 and args.cloud is None:
        parser.error("--max-gap needs --cloud")
    if args.exclude and not Path(f"{args.input}.vis").exists():
        parser.error(f"--exclude needs {args.input}.vis from stereo_fusion")
    try:
        args.footprint = np.array([[float(v) for v in corner.split(",")]
                                   for corner in args.footprint.split()]).reshape(-1, 2)
    except ValueError:
        parser.error('--footprint must look like "a,b a,b a,b"')
    if 0 < len(args.footprint) < 3:
        parser.error("--footprint needs at least three corners")
    return args


def fill_small_holes(mesh: o3d.geometry.TriangleMesh, max_radius: float) -> tuple[int, int]:
    """Close boundary loops within ``max_radius`` of their centroid with a fan, in place.

    Open3D's VTK hole filler crashed (access violation) on an 11M-triangle
    Poisson mesh, so the loops are traced here. Loops through a vertex with
    more than one outgoing boundary edge are ambiguous and left open.
    """
    triangles = np.asarray(mesh.triangles)
    vertices = np.asarray(mesh.vertices)
    count = len(vertices)
    half = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    undirected = np.sort(half, axis=1)
    _, inverse, uses = np.unique(undirected[:, 0] * count + undirected[:, 1],
                                 return_inverse=True, return_counts=True)
    border = half[uses[inverse.ravel()] == 1]
    # Walk each boundary edge backwards, so a fan triangle (p, next, centre)
    # holds the reverse of its neighbour's edge and keeps the orientation.
    starts, ends = border[:, 1], border[:, 0]
    out_degree = np.bincount(starts, minlength=count)
    following = np.full(count, -1, dtype=np.int64)
    simple = out_degree[starts] == 1
    following[starts[simple]] = ends[simple]
    following[out_degree > 1] = -1

    visited = np.zeros(count, dtype=bool)
    new_vertices, new_triangles, holes = [], [], 0
    for start in starts[simple]:
        if visited[start]:
            continue
        loop, current = [], int(start)
        while current >= 0 and not visited[current]:
            visited[current] = True
            loop.append(current)
            current = int(following[current])
        if current != start or len(loop) < 3:
            continue
        points = vertices[loop]
        centre = points.mean(axis=0)
        if np.linalg.norm(points - centre, axis=1).max() > max_radius:
            continue
        loop = np.asarray(loop)
        centre_index = count + len(new_vertices)
        new_vertices.append(centre)
        new_triangles.append(np.stack((loop, np.roll(loop, -1), np.full(len(loop), centre_index)), 1))
        holes += 1
    if not holes:
        return 0, 0
    added = np.concatenate(new_triangles)
    colours = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    mesh.vertices = o3d.utility.Vector3dVector(np.vstack((vertices, new_vertices)))
    mesh.triangles = o3d.utility.Vector3iVector(np.vstack((triangles, added)))
    if colours is not None:
        # Each centre takes its loop's mean colour.
        loop_colours = [colours[tri[:, 0]].mean(axis=0) for tri in new_triangles]
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack((colours, loop_colours)))
    return holes, len(added)


def horizontal_axes(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP's x axis laid flat, and up x that: the footprint's a and b."""
    a = np.array([1.0, 0.0, 0.0]) - up[0] * up
    if np.linalg.norm(a) < 0.1:
        a = np.array([0.0, 0.0, 1.0]) - up[2] * up
    a /= np.linalg.norm(a)
    return a, np.cross(up, a)


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd test of 2-D points against a polygon."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (x < at)
    return inside


def write_top_view(path: Path, ab: np.ndarray, height: np.ndarray, polygon: np.ndarray) -> None:
    """Highest surface per pixel, coloured by height, on a 0.5-unit a/b grid."""
    import cv2

    per_unit = 60
    lo, hi = np.floor(ab.min(0)), np.ceil(ab.max(0))
    width, rows = ((hi - lo) * per_unit).astype(int) + 1
    col = ((ab[:, 0] - lo[0]) * per_unit).astype(int)
    row = ((hi[1] - ab[:, 1]) * per_unit).astype(int)  # b points up the image
    order = np.argsort(height)
    level = np.clip((height - np.percentile(height, 1)) / np.ptp(np.percentile(height, [1, 99])), 0, 1)
    image = np.full((rows, width, 3), 30, np.uint8)
    image[row[order], col[order]] = cv2.applyColorMap(
        (level[order] * 255).astype(np.uint8)[:, None], cv2.COLORMAP_VIRIDIS)[:, 0]
    for value in np.arange(lo[0], hi[0] + 0.01, 0.5):
        x = int((value - lo[0]) * per_unit)
        cv2.line(image, (x, 0), (x, rows - 1), (90, 90, 90) if value % 1 else (0, 140, 255), 1)
        if value % 1 == 0:
            cv2.putText(image, f"a={value:g}", (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    for value in np.arange(lo[1], hi[1] + 0.01, 0.5):
        y = int((hi[1] - value) * per_unit)
        cv2.line(image, (0, y), (width - 1, y), (90, 90, 90) if value % 1 else (0, 140, 255), 1)
        if value % 1 == 0:
            cv2.putText(image, f"b={value:g}", (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    if len(polygon):
        corners = np.stack(((polygon[:, 0] - lo[0]) * per_unit, (hi[1] - polygon[:, 1]) * per_unit), 1)
        cv2.polylines(image, [corners.astype(np.int32)], True, (0, 0, 255), 2)
    cv2.imwrite(str(path), image)


def far_from_cloud(
    vertices: np.ndarray, cloud_path: Path, max_gap: float, spacing_cap: float,
) -> tuple[np.ndarray, dict]:
    """Vertices farther from the cloud than ``max_gap`` point spacings."""
    from scipy.spatial import cKDTree

    points = np.asarray(o3d.io.read_point_cloud(str(cloud_path)).points)
    tree = cKDTree(points)
    distance, nearest = tree.query(vertices, k=1, workers=-1)
    used, inverse = np.unique(nearest, return_inverse=True)
    # Spacing at a point: distance to its 8th neighbour (k=9 counts itself).
    spacing = tree.query(points[used], k=9, workers=-1)[0][:, -1]
    floor = float(np.median(spacing))
    # On the cabinet capture a blob between the cabinet tops sat on points
    # 20x the median spacing apart; the sparsest real wall was under 3x.
    limit = max_gap * np.clip(spacing, floor, spacing_cap * floor)[inverse.ravel()]
    far = distance > limit
    return far, {
        "cloud": str(cloud_path),
        "max_gap": max_gap,
        "spacing_cap": spacing_cap,
        "median_spacing": floor,
        "spacing_p95": float(np.percentile(spacing, 95)),
        "vertices_far": int(far.sum()),
    }


def seen_only_by(cloud_path: Path, pattern: str) -> tuple[np.ndarray, int]:
    """Points of a fused cloud whose every observation is an image matching ``pattern``.

    stereo_fusion writes ``<cloud>.vis``: a uint64 point count, then per point
    a uint32 count and that many indices into the dense model's images in
    image_id order. Returns the mask and the number of matching images.
    """
    regex = re.compile(pattern)
    frames = sorted(read_frames(cloud_path.parent / "sparse" / "images.bin"), key=lambda f: f.id)
    excluded = np.array([bool(regex.search(frame.name)) for frame in frames])
    raw = np.fromfile(f"{cloud_path}.vis", dtype=np.uint32)
    count = int(raw[0]) | int(raw[1]) << 32
    lengths = np.empty(count, dtype=np.int64)
    heads = np.empty(count, dtype=np.int64)
    position = 2
    for i in range(count):
        heads[i] = position
        lengths[i] = raw[position]
        position += 1 + int(lengths[i])
    if position != len(raw):
        raise ValueError(f"{cloud_path}.vis does not match its point count")
    is_index = np.ones(len(raw), dtype=bool)
    is_index[:2] = False
    is_index[heads] = False
    owner = np.repeat(np.arange(count, dtype=np.int32), lengths)
    hits = np.bincount(owner[excluded[raw[is_index]]], minlength=count)
    return (hits == lengths) & (lengths > 0), int(excluded.sum())


def look_at_point(centres: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Point minimising the summed squared distance to every optical axis."""
    projectors = np.eye(3)[None] - directions[:, :, None] * directions[:, None, :]
    return np.linalg.solve(projectors.sum(axis=0), np.einsum("nij,nj->i", projectors, centres))


def cylinder(points: np.ndarray, centre: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Height along ``up`` and horizontal distance from the focus axis."""
    offset = points - centre
    height = offset @ up
    radial = np.linalg.norm(offset - np.outer(height, up), axis=1)
    return height, radial


def write_cloud(path: Path, cloud: o3d.geometry.PointCloud) -> None:
    points = np.asarray(cloud.points)
    data = np.empty(len(points), dtype=CLOUD_DTYPE)
    for axis, name in enumerate("xyz"):
        data[name] = points[:, axis]
    normals = np.asarray(cloud.normals) if cloud.has_normals() else np.zeros_like(points)
    for axis, name in enumerate(("nx", "ny", "nz")):
        data[name] = normals[:, axis]
    colours = np.asarray(cloud.colors) if cloud.has_colors() else np.full_like(points, 0.5)
    for axis, name in enumerate(("red", "green", "blue")):
        data[name] = np.clip(np.round(colours[:, axis] * 255.0), 0, 255)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(data)}\n"
        + "".join(f"property float {n}\n" for n in ("x", "y", "z", "nx", "ny", "nz"))
        + "".join(f"property uchar {n}\n" for n in ("red", "green", "blue"))
        + "end_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())


def main() -> None:
    args = parse_args()
    frames = read_frames(args.sparse / "images.bin")
    centres = np.array([frame.center for frame in frames])
    forwards = np.array([frame.forward for frame in frames])
    centre = np.array(args.center) if args.center else look_at_point(centres, forwards)

    mesh = o3d.io.read_triangle_mesh(str(args.input))
    is_mesh = len(mesh.triangles) > 0
    cloud = None if is_mesh else o3d.io.read_point_cloud(str(args.input))
    points = np.asarray(mesh.vertices if is_mesh else cloud.points)
    kind = "mesh" if is_mesh else "point cloud"
    print(f"Input {kind}: {len(points):,} points"
          + (f", {len(mesh.triangles):,} triangles" if is_mesh else ""), flush=True)

    up = camera_up(np.array([frame.rotation for frame in frames]))
    if is_mesh:
        mesh.compute_triangle_normals()
        normals = np.asarray(mesh.triangle_normals)
    else:
        normals = np.asarray(cloud.normals) if cloud.has_normals() else np.empty((0, 3))
    camera_score = None
    if len(normals):
        up, score, camera_score = refine_up(up, normals)
        print(f"Up axis {np.round(up, 4).tolist()}: level/plumb surface "
              f"{camera_score:.1%} -> {score:.1%}", flush=True)

    height, radial = cylinder(points, centre, up)
    axis_a, axis_b = horizontal_axes(up)
    ab = (points - centre) @ np.stack((axis_a, axis_b), axis=1)
    if args.report:
        if args.report_image is not None:
            write_top_view(args.report_image, ab, height, args.footprint)
            print(f"Top view: {args.report_image}", flush=True)
        camera_height, camera_radial = cylinder(centres, centre, up)
        quantiles = (5, 25, 50, 75, 90, 95, 99)

        def table(values):
            return dict(zip(quantiles, np.percentile(values, quantiles).round(4).tolist()))

        print(json.dumps({
            "focus_colmap": centre.tolist(),
            "up_colmap": up.tolist(),
            "camera_radial_pct": table(camera_radial),
            "camera_height_pct": table(camera_height),
            "surface_radial_pct": table(radial),
            "surface_height_pct": table(height),
        }, indent=2))
        return

    keep = np.ones(len(points), dtype=bool)
    if args.radius > 0:
        keep &= radial <= args.radius
    keep &= (height >= -args.below) & (height <= args.above)
    print(f"Cylinder keeps {int(keep.sum()):,} of {len(points):,} points", flush=True)
    if len(args.footprint):
        keep &= inside_polygon(ab, args.footprint)
        print(f"Footprint keeps {int(keep.sum()):,}", flush=True)
    excluded_points = 0
    if args.exclude and not is_mesh:
        ghost, excluded_images = seen_only_by(args.input, args.exclude)
        excluded_points = int((keep & ghost).sum())
        keep &= ~ghost
        print(f"Exclude: {excluded_images} images match; dropped {excluded_points:,} points "
              f"only they saw, {int(keep.sum()):,} remain", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "kind": kind,
        "focus_colmap": centre.tolist(),
        "up_colmap": up.tolist(),
        "radius": args.radius,
        "below": args.below if np.isfinite(args.below) else None,
        "above": args.above if np.isfinite(args.above) else None,
        "footprint_axes_colmap": [axis_a.tolist(), axis_b.tolist()],
        "footprint": args.footprint.tolist(),
    }
    if args.exclude and not is_mesh:
        summary.update({"exclude": args.exclude, "excluded_points": excluded_points})
    if not is_mesh:
        write_cloud(args.output, cloud.select_by_index(np.nonzero(keep)[0]))
        summary["points"] = int(keep.sum())
    else:
        triangles = np.asarray(mesh.triangles)
        mesh.remove_triangles_by_mask(~keep[triangles].all(axis=1))
        mesh.remove_unreferenced_vertices()
        if args.max_gap > 0:
            far, gap = far_from_cloud(np.asarray(mesh.vertices), args.cloud, args.max_gap,
                                      args.spacing_cap)
            mesh.remove_vertices_by_mask(far)
            print(f"Gap cull: dropped {gap['vertices_far']:,} vertices beyond {args.max_gap} "
                  f"spacings (median spacing {gap['median_spacing']:.4g}); "
                  f"{len(mesh.triangles):,} triangles remain", flush=True)
            summary["gap_cull"] = gap
        clusters, counts, _ = mesh.cluster_connected_triangles()
        clusters = np.asarray(clusters)
        counts = np.asarray(counts)
        small = counts < args.min_component * counts.max()
        mesh.remove_triangles_by_mask(small[clusters])
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()
        print(
            f"Removed {int(small.sum()):,} of {len(counts):,} connected pieces; "
            f"{len(mesh.triangles):,} triangles remain",
            flush=True,
        )
        if args.fill_holes > 0:
            # Plain walls give MVS nothing to match, so they come out as sheets
            # with holes; photos project onto the patches like any surface.
            filled, added = fill_small_holes(mesh, args.fill_holes)
            print(f"Hole fill (radius <= {args.fill_holes}): {filled:,} holes, "
                  f"+{added:,} triangles", flush=True)
            summary.update({"fill_holes_radius": args.fill_holes, "holes_filled": filled,
                            "fill_triangles_added": added})
        o3d.io.write_triangle_mesh(str(args.output), mesh, write_ascii=False, compressed=False)
        summary.update({
            "min_component": args.min_component,
            "components_removed": int(small.sum()),
            "triangles": len(mesh.triangles),
            "vertices": len(mesh.vertices),
        })
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
