"""Import every OBJ from a tiled-mesh manifest into one Blender collection.

Run from Blender's scripting workspace, or from a terminal:

    blender --python segmentation/import_tiled_meshes_blender.py -- \
        runs/road_mesh_tiles_hd/mesh_manifest.json output.blend

The OBJ tiles already use the same COLMAP coordinate system, so no transforms
are applied during assembly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy


def import_obj(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.import_scene.obj(filepath=str(path), axis_forward="-Z", axis_up="Y")
    return [obj for obj in bpy.data.objects if obj not in before]


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise SystemExit("Pass mesh_manifest.json after --")
    manifest_path = Path(argv[0]).resolve()
    output_blend = Path(argv[1]).resolve() if len(argv) > 1 else None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))

    collection = bpy.data.collections.get("road_mesh_tiles_hd")
    if collection is None:
        collection = bpy.data.collections.new("road_mesh_tiles_hd")
        bpy.context.scene.collection.children.link(collection)

    for index, tile in enumerate(manifest["tiles"], start=1):
        path = Path(tile["obj"])
        print(f"Importing {index}/{len(manifest['tiles'])}: {path}", flush=True)
        imported = import_obj(path)
        for obj in imported:
            obj.name = f"{tile['id']}_{obj.name}"
            for old_collection in list(obj.users_collection):
                old_collection.objects.unlink(obj)
            collection.objects.link(obj)

    if output_blend is not None:
        bpy.ops.wm.save_as_mainfile(filepath=str(output_blend))
        print(f"Saved {output_blend}", flush=True)


if __name__ == "__main__":
    main()
