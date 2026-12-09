"""Assemble every textured tile into one Blender scene.

Each tile's ``asset.blend`` holds two objects: the textured deliverable
``road_asset`` and the hidden high-poly source the bake needed. Only the former
is appended here, so the combined file stays a fraction of the size of the
tiles put together while keeping the exact material each bake produced,
``Normal_detail`` included.

Textures stay as external files next to their own tile, so this file only
references them and does not duplicate 4K images.

    blender --background --python asset_pipeline/assemble_tiles_blend.py -- \\
        runs/road_asset_hd runs/road_asset_hd/road_full.blend
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

ASSET_OBJECT = "road_asset"


def append_asset(blend_path: Path) -> list[bpy.types.Object]:
    """Append the textured object from one tile, leaving the high-poly behind."""
    before = set(bpy.data.objects)
    directory = f"{blend_path}/Object/"
    try:
        bpy.ops.wm.append(
            filepath=f"{directory}{ASSET_OBJECT}",
            directory=directory,
            filename=ASSET_OBJECT,
        )
    except RuntimeError as error:
        print(f"  {blend_path.parent.name}: append failed: {error}")
        return []
    return [obj for obj in bpy.data.objects if obj not in before]


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("usage: ... -- <asset root> <output .blend>")
    asset_root = Path(argv[0]).resolve()
    output = Path(argv[1]).resolve()

    manifest_path = asset_root / "asset_manifest.json"
    if manifest_path.exists():
        # PowerShell writes UTF-8 with a BOM.
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        tiles = [Path(entry["blend"]) for entry in manifest["assets"]]
    else:
        tiles = sorted(asset_root.glob("tile_*/asset.blend"))
    if not tiles:
        raise SystemExit(f"No tile blends found under {asset_root}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.data.collections.new("road_tiles")
    bpy.context.scene.collection.children.link(collection)

    total_faces = 0
    imported = 0
    for blend_path in tiles:
        if not blend_path.exists():
            print(f"  missing: {blend_path}")
            continue
        objects = append_asset(blend_path)
        for obj in objects:
            for parent in list(obj.users_collection):
                parent.objects.unlink(obj)
            collection.objects.link(obj)
            obj.hide_render = False
            obj.hide_set(False)
            if obj.type == "MESH":
                total_faces += len(obj.data.polygons)
        if objects:
            imported += 1
            print(f"  {blend_path.parent.name}: {len(objects)} object(s)", flush=True)

    if not imported:
        raise SystemExit("Nothing was appended; check the tile blends.")

    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print(
        json.dumps(
            {
                "tiles_appended": imported,
                "objects": len(collection.objects),
                "triangles": total_faces,
                "output": str(output),
                "textures": "referenced from each tile directory, not packed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
