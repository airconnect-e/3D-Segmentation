"""UV-unwrap one mesh into a single atlas and export it, coordinates unchanged.

Run inside Blender in background mode. It prepares the input for
``bake_photo_atlas.py``: optional decimation, smart_project charts, then a
concave island pack sized for the target texture, so the gutter is a fixed
number of texels at that resolution.

The PLY is imported and the OBJ exported with identity axes (forward Y, up Z),
so the written vertices stay in COLMAP world coordinates and the photographs
still project onto them.

    blender --background --factory-startup --python blender_uv_unwrap.py -- \
        --input mesh.ply --output mesh_uv.obj --texture-size 16384
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--texture-size", type=int, default=16384)
    parser.add_argument("--padding", type=float, default=4.0,
                        help="Gutter between islands in texels at --texture-size.")
    parser.add_argument("--angle-limit", type=float, default=66.0,
                        help="smart_project angle limit in degrees.")
    parser.add_argument("--target-faces", type=int, default=0,
                        help="Collapse-decimate above this face count; zero keeps every face.")
    parser.add_argument("--shape-method", default="CONCAVE",
                        choices=("CONCAVE", "CONVEX", "AABB"))
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    return args


def measure_uv_fill(mesh: bpy.types.Mesh) -> float:
    """Fraction of the unit UV square that triangles cover."""
    layer = mesh.uv_layers.active
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    starts = starts[totals == 3]
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    a, b, c = uv[starts], uv[starts + 1], uv[starts + 2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    return float(np.abs(cross).sum() * 0.5)


def main() -> None:
    args = parse_args()
    started = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.ply_import(
        filepath=str(args.input.resolve()), forward_axis="Y", up_axis="Z",
        merge_verts=True, import_colors="NONE",
    )
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    if obj.matrix_world != obj.matrix_world.Identity(4):
        raise RuntimeError("PLY import applied a transform; COLMAP coordinates would be lost")
    source_faces = len(obj.data.polygons)

    if args.target_faces and source_faces > args.target_faces:
        modifier = obj.modifiers.new("Decimate", type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = args.target_faces / source_faces
        modifier.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    print(f"Faces: {source_faces:,} -> {len(obj.data.polygons):,}", flush=True)

    margin = args.padding / args.texture_size
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    tick = time.time()
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(args.angle_limit), island_margin=margin,
        area_weight=0.0, correct_aspect=True, scale_to_bounds=False,
    )
    print(f"smart_project {time.time() - tick:.1f}s", flush=True)
    tick = time.time()
    # smart_project packs islands as boxes; a concave pack fills far more of
    # the atlas, and the margin is a fraction of the texture so the gutter is
    # exactly --padding texels whatever the island count.
    bpy.ops.uv.pack_islands(
        rotate=True, margin_method="FRACTION", margin=margin,
        shape_method=args.shape_method,
    )
    print(f"pack_islands {time.time() - tick:.1f}s", flush=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    fill = measure_uv_fill(obj.data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.obj_export(
        filepath=str(args.output.resolve()), export_selected_objects=True,
        export_uv=True, export_normals=True, export_colors=False,
        export_materials=False, export_triangulated_mesh=True,
        forward_axis="Y", up_axis="Z",
    )
    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "source_faces": source_faces,
        "faces": len(obj.data.polygons),
        "texture_size": args.texture_size,
        "padding_texels": args.padding,
        "angle_limit_deg": args.angle_limit,
        "shape_method": args.shape_method,
        "uv_fill_fraction": round(fill, 6),
        "seconds": round(time.time() - started, 1),
    }
    args.output.with_suffix(".uv.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
