"""Render one high-detail OBJ tile with vertex colors in Blender."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) != 2:
        raise SystemExit("Usage: blender --background --python script.py -- input.obj output.png")
    input_obj = Path(argv[0]).resolve()
    output_png = Path(argv[1]).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(
        filepath=str(input_obj),
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("OBJ import produced no mesh objects")

    for obj in meshes:
        color_attributes = obj.data.color_attributes
        print(f"{obj.name}: {len(obj.data.vertices):,} vertices, {len(obj.data.polygons):,} faces")
        print(f"Color attributes: {[attribute.name for attribute in color_attributes]}")
        if not color_attributes and obj.data.materials:
            # Textured OBJ/MTL output already has the intended baked material.
            continue
        material = bpy.data.materials.new(name=f"{obj.name}_vertex_rgb")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.9
        bsdf.inputs["Metallic"].default_value = 0.0
        if color_attributes:
            attribute = nodes.new("ShaderNodeVertexColor")
            active_color = color_attributes.active_color or color_attributes[0]
            attribute.layer_name = active_color.name
            links.new(attribute.outputs["Color"], bsdf.inputs["Base Color"])
        else:
            bsdf.inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1.0)
        obj.data.materials.clear()
        obj.data.materials.append(material)

    corners = []
    for obj in meshes:
        corners.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    minimum = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    maximum = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = (minimum + maximum) * 0.5
    extent = maximum - minimum
    horizontal = max(extent.x, extent.y, 0.1)

    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    camera.location = center + Vector((horizontal * 0.48, -horizontal * 0.82, horizontal * 0.72))
    camera_data.lens = 52
    camera_data.clip_start = 0.001
    camera_data.clip_end = horizontal * 20
    look_at(camera, center)

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 1.2
    sun_data.angle = math.radians(20)
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(28), math.radians(-20), math.radians(35))

    area_data = bpy.data.lights.new("Fill", type="AREA")
    area_data.energy = min(500, max(20, 50 * horizontal * horizontal))
    area_data.shape = "DISK"
    area_data.size = horizontal * 2
    area = bpy.data.objects.new("Fill", area_data)
    bpy.context.scene.collection.objects.link(area)
    area.location = center + Vector((0, 0, horizontal * 2))
    look_at(area, center)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output_png)
    scene.render.film_transparent = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = (0.006, 0.008, 0.012)
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {output_png}")


if __name__ == "__main__":
    main()
