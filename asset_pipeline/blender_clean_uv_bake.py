"""Clean, UV unwrap, texture-bake, and export one polygon mesh tile.

This script is intended to run inside Blender in background mode. It cleans and
decimates the high-poly tile, unwraps it, and bakes tangent normal and AO maps
plus constant roughness/metallic maps.

BaseColor has two sources:

``--photo-scene``
    Project the original COLMAP photographs onto the surface. Detail is then
    limited by the source images, which carry far more colour samples than the
    mesh has vertices. This is the high-resolution path.

default
    Bake the input OBJ's vertex RGB. Detail is capped by vertex density, and
    crack/joint/patching vertices carry flat palette colours rather than
    photographic texture.

``--label-map`` writes the semantic classes to their own ``Label.png`` mask so
the class overlay no longer has to destroy BaseColor texture.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Class colours written by segmentation/export_labeled_mesh_obj.py, in the same
# order as its PALETTE (background, crack, joint, patching).
SEMANTIC_PALETTE = (
    (0, 0, 0),
    (235, 65, 55),
    (70, 205, 105),
    (245, 165, 45),
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--texture-size", type=int, default=4096)
    parser.add_argument("--target-faces", type=int, default=1_000_000)
    parser.add_argument("--fill-hole-sides", type=int, default=32)
    parser.add_argument("--merge-distance", type=float, default=1e-6)
    parser.add_argument(
        "--voxel-size", type=float, default=0.0,
        help="Optional voxel remesh size; zero keeps the original surface topology.",
    )
    parser.add_argument(
        "--bake-margin", type=int, default=2,
        help="Pixel dilation applied after baking. Clamped to the island margin "
             "so a bake cannot bleed across a neighbouring UV island.",
    )
    parser.add_argument(
        "--uv-island-margin", type=float, default=2.0,
        help="Gutter between UV islands in pixels. Lower fills more of the "
             "atlas; higher is safer against seam bleed.",
    )
    parser.add_argument(
        "--uv-angle-limit", type=float, default=89.0,
        help="smart_project angle limit. Higher makes fewer, larger islands, "
             "which pack far better on a near-planar road surface.",
    )
    parser.add_argument(
        "--uv-min-fill", type=float, default=0.10,
        help="Halve the island margin until this fraction of the atlas is used.",
    )
    parser.add_argument(
        "--cage-extrusion", type=float, default=0.0,
        help="Selected-to-active bake cage; zero chooses 0.05%% of the mesh diagonal.",
    )
    parser.add_argument("--roughness", type=float, default=0.82)
    parser.add_argument(
        "--photo-scene", type=Path, default=None,
        help="COLMAP scene directory with images/ and sparse/0/. Enables "
             "photo-projected BaseColor instead of a vertex-colour bake.",
    )
    parser.add_argument("--photo-images-dir", type=Path, default=None)
    parser.add_argument("--photo-sparse-dir", type=Path, default=None)
    parser.add_argument("--photo-max-cameras", type=int, default=120)
    parser.add_argument(
        "--photo-cosine-exponent", type=float, default=8.0,
        help="View-weight sharpness; higher lets the most perpendicular photo dominate.",
    )
    parser.add_argument(
        "--photo-min-angle-deg", type=float, default=85.0,
        help="Widest surface-to-view angle still accepted. A forward-facing road "
             "capture sees most of the surface at a grazing angle, so 78 deg "
             "rejected roughly a fifth of the atlas.",
    )
    parser.add_argument("--photo-border-margin", type=int, default=8)
    parser.add_argument("--photo-max-distance", type=float, default=0.0)
    parser.add_argument("--photo-no-occlusion", action="store_true")
    parser.add_argument("--photo-occlusion-scale", type=int, default=2)
    parser.add_argument("--photo-occlusion-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--photo-inpaint-steps", type=int, default=48,
        help="Grow photographed colour this many texels into any remaining gap, "
             "so uncovered texels never fall back to a flat class colour.",
    )
    parser.add_argument(
        "--label-map", action="store_true",
        help="Also bake the semantic classes to a separate Label.png mask.",
    )
    parser.add_argument(
        "--detail-dir", type=Path, default=None,
        help="Output of build_detail_maps.py. Bakes Normal_detail.png from "
             "relief the AI depth sees and COLMAP missed. Requires --photo-scene "
             "for the camera geometry. This relief is INFERRED, not measured: "
             "use it for shading, never as a depth measurement.",
    )
    parser.add_argument(
        "--detail-strength", type=float, default=0.5,
        help="Multiplier on the detail slope before it becomes a normal.",
    )
    parser.add_argument(
        "--detail-auto-percentile", type=float, default=95.0,
        help="Scale the slope so this percentile lands at the tilt ceiling. "
             "Without it the result depends on how finely each tile happens to "
             "be unwrapped, and a small tile saturates every texel. Zero "
             "disables it and uses --detail-strength raw.",
    )
    parser.add_argument(
        "--detail-max-tilt-deg", type=float, default=30.0,
        help="Hard ceiling on the tilt any inferred detail texel may add. The "
             "residual has a long tail, and without this a handful of texels "
             "become near-vertical facets that read as noise.",
    )
    args = parser.parse_args(argv)
    if args.texture_size not in {1024, 2048, 4096, 8192, 16384}:
        parser.error("--texture-size must be 1024, 2048, 4096, 8192, or 16384")
    if args.target_faces < 100 or args.fill_hole_sides < 0:
        parser.error("Invalid cleanup limits")
    if args.photo_max_cameras < 1:
        parser.error("--photo-max-cameras must be at least 1")
    if args.uv_island_margin <= 0:
        parser.error("--uv-island-margin must be greater than zero")
    if not 0.0 < args.uv_angle_limit <= 89.9:
        parser.error("--uv-angle-limit must be between 0 and 89.9 degrees")
    if not 0.0 < args.uv_min_fill < 1.0:
        parser.error("--uv-min-fill must be between 0 and 1")
    if not 0.0 < args.photo_min_angle_deg < 90.0:
        parser.error("--photo-min-angle-deg must be between 0 and 90")
    if args.detail_dir is not None:
        if args.photo_scene is None:
            parser.error("--detail-dir needs --photo-scene for the camera poses")
        args.detail_dir = args.detail_dir.resolve()
        if not (args.detail_dir / "detail_manifest.json").exists():
            parser.error(f"No detail_manifest.json in {args.detail_dir}")
    if args.photo_scene is not None:
        # Blender resolves relative paths against its own working directory, so
        # every photo path is made absolute here instead.
        args.photo_scene = args.photo_scene.resolve()
        args.photo_images_dir = (
            args.photo_scene / "images" if args.photo_images_dir is None
            else args.photo_images_dir.resolve()
        )
        args.photo_sparse_dir = (
            args.photo_scene / "sparse" / "0" if args.photo_sparse_dir is None
            else args.photo_sparse_dir.resolve()
        )
        for label, path in (
            ("--photo-images-dir", args.photo_images_dir),
            ("--photo-sparse-dir", args.photo_sparse_dir),
        ):
            if not path.is_dir():
                parser.error(f"{label} does not exist: {path}")
    return args


def import_obj(path: Path) -> bpy.types.Object:
    bpy.ops.wm.obj_import(
        filepath=str(path.resolve()), forward_axis="NEGATIVE_Z", up_axis="Y"
    )
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("OBJ import produced no mesh")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def make_vertex_color_material(obj: bpy.types.Object) -> bpy.types.Material:
    material = bpy.data.materials.new("source_vertex_rgb")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.9
    colors = obj.data.color_attributes
    if colors:
        node = nodes.new("ShaderNodeVertexColor")
        node.layer_name = (colors.active_color or colors[0]).name
        links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material


def clean_low_mesh(obj: bpy.types.Object, args: argparse.Namespace) -> None:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=args.merge_distance)
    bm.to_mesh(mesh)
    bm.free()
    mesh.validate(clean_customdata=False)
    mesh.update()

    if args.fill_hole_sides:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.fill_holes(sides=args.fill_hole_sides)
        bpy.ops.object.mode_set(mode="OBJECT")

    if args.voxel_size > 0:
        mesh.remesh_voxel_size = args.voxel_size
        mesh.remesh_voxel_adaptivity = 0.0
        mesh.use_remesh_preserve_volume = True
        mesh.use_remesh_preserve_attributes = False
        bpy.ops.object.voxel_remesh()

    face_count = len(obj.data.polygons)
    if face_count > args.target_faces:
        modifier = obj.modifiers.new("TargetFaceDecimate", type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = max(0.001, args.target_faces / face_count)
        modifier.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.data.validate(clean_customdata=False)
    obj.data.update()
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    obj.data.update()


def measure_uv_fill(obj: bpy.types.Object) -> float:
    """Return the fraction of UV space the triangles actually occupy."""
    mesh = obj.data
    layer = mesh.uv_layers.active
    if layer is None or not len(mesh.polygons):
        return 0.0
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    mesh.polygons.foreach_get("loop_start", starts)
    starts = starts[totals == 3]
    if not len(starts):
        return 0.0
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    a, b, c = uv[starts], uv[starts + 1], uv[starts + 2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (
        c[:, 0] - a[:, 0]
    ) * (b[:, 1] - a[:, 1])
    return float(np.abs(cross).sum() * 0.5)


def unwrap(
    obj: bpy.types.Object,
    texture_size: int,
    island_margin_px: float,
    angle_limit_deg: float,
    minimum_fill: float,
) -> tuple[float, float]:
    """Unwrap the mesh, shrinking the island margin until the atlas is usable.

    ``smart_project`` pads every island by ``island_margin`` UV units. A dense
    Poisson tile produces a very large number of islands, so a margin tuned for
    a low-poly asset can consume almost the whole atlas: at 4K a 16 px margin
    left one 300k-face tile filling 0.67% of its texture. The margin is
    therefore halved until the measured fill clears ``minimum_fill``.
    """
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)

    margin = float(island_margin_px)
    best_fill = -1.0
    best_margin = margin
    for _ in range(6):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(angle_limit_deg),
            island_margin=margin / texture_size,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        fill = measure_uv_fill(obj)
        if fill > best_fill:
            best_fill, best_margin = fill, margin
        if fill >= minimum_fill or margin <= 0.25:
            break
        print(
            f"UV fill {fill * 100:.2f}% below {minimum_fill * 100:.0f}%; "
            f"retrying with a {margin / 2:.2f} px island margin",
            flush=True,
        )
        margin /= 2.0

    if best_margin != margin:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(angle_limit_deg),
            island_margin=best_margin / texture_size,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")
        best_fill = measure_uv_fill(obj)

    print(
        f"UV atlas fill {best_fill * 100:.2f}% "
        f"({best_fill * texture_size * texture_size:,.0f} texels) "
        f"at a {best_margin:.2f} px island margin",
        flush=True,
    )
    return best_fill, best_margin


def new_image(name: str, size: int, non_color: bool = False) -> bpy.types.Image:
    image = bpy.data.images.new(name, width=size, height=size, alpha=False, float_buffer=False)
    if non_color:
        image.colorspace_settings.name = "Non-Color"
    return image


def save_image(image: bpy.types.Image, path: Path) -> None:
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()


def select_for_bake(high: bpy.types.Object | None, low: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    if high is not None:
        high.hide_set(False)
        high.select_set(True)
    low.hide_set(False)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low


def bake_to_image(
    image: bpy.types.Image,
    image_node: bpy.types.ShaderNodeTexImage,
    high: bpy.types.Object | None,
    low: bpy.types.Object,
    bake_type: str,
    margin: int,
    cage_extrusion: float,
) -> None:
    image_node.image = image
    low.active_material.node_tree.nodes.active = image_node
    select_for_bake(high, low)
    kwargs = {
        "type": bake_type,
        "use_selected_to_active": high is not None,
        "margin": margin,
        "use_clear": True,
    }
    if high is not None:
        kwargs["cage_extrusion"] = cage_extrusion
        kwargs["max_ray_distance"] = cage_extrusion * 4
    if bake_type == "DIFFUSE":
        kwargs["pass_filter"] = {"COLOR"}
    if bake_type == "NORMAL":
        kwargs["normal_space"] = "TANGENT"
    bpy.ops.object.bake(**kwargs)


def make_bake_material(low: bpy.types.Object) -> tuple[bpy.types.Material, bpy.types.ShaderNodeTexImage]:
    material = bpy.data.materials.new("road_baked_pbr")
    material.use_nodes = True
    image_node = material.node_tree.nodes.new("ShaderNodeTexImage")
    material.node_tree.nodes.active = image_node
    low.data.materials.clear()
    low.data.materials.append(material)
    return material, image_node


def blend_tangent_normals(
    nodes, links, base_colour, detail_colour
):
    """Layer a detail tangent normal over the geometric one, UDN style.

    Blender's Normal Map node has no normal input, so two of them cannot be
    chained. The two maps are decoded to vectors instead, their tangent x and y
    added while the geometric z is kept, then re-encoded for a single Normal Map
    node. Adding all three components instead would flatten the geometry, since
    a neutral detail texel is (0, 0, 1).
    """
    decoded = []
    for colour in (base_colour, detail_colour):
        decode = nodes.new("ShaderNodeVectorMath")
        decode.operation = "MULTIPLY_ADD"
        decode.inputs[1].default_value = (2.0, 2.0, 2.0)
        decode.inputs[2].default_value = (-1.0, -1.0, -1.0)
        links.new(colour, decode.inputs[0])
        separate = nodes.new("ShaderNodeSeparateXYZ")
        links.new(decode.outputs["Vector"], separate.inputs[0])
        decoded.append(separate)

    combine = nodes.new("ShaderNodeCombineXYZ")
    for index, axis in enumerate(("X", "Y")):
        add = nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        links.new(decoded[0].outputs[axis], add.inputs[0])
        links.new(decoded[1].outputs[axis], add.inputs[1])
        links.new(add.outputs["Value"], combine.inputs[index])
    links.new(decoded[0].outputs["Z"], combine.inputs[2])

    normalize = nodes.new("ShaderNodeVectorMath")
    normalize.operation = "NORMALIZE"
    links.new(combine.outputs["Vector"], normalize.inputs[0])

    encode = nodes.new("ShaderNodeVectorMath")
    encode.operation = "MULTIPLY_ADD"
    encode.inputs[1].default_value = (0.5, 0.5, 0.5)
    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
    links.new(normalize.outputs["Vector"], encode.inputs[0])
    return encode.outputs["Vector"]


def configure_pbr_material(
    material: bpy.types.Material,
    base: bpy.types.Image,
    normal: bpy.types.Image,
    roughness: bpy.types.Image,
    metallic: bpy.types.Image,
    detail: bpy.types.Image | None = None,
) -> None:
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    base_node = nodes.new("ShaderNodeTexImage")
    base_node.image = base
    normal_node = nodes.new("ShaderNodeTexImage")
    normal_node.image = normal
    normal_map = nodes.new("ShaderNodeNormalMap")
    rough_node = nodes.new("ShaderNodeTexImage")
    rough_node.image = roughness
    metal_node = nodes.new("ShaderNodeTexImage")
    metal_node.image = metallic
    links.new(base_node.outputs["Color"], bsdf.inputs["Base Color"])
    if detail is not None:
        detail_node = nodes.new("ShaderNodeTexImage")
        detail_node.image = detail
        blended = blend_tangent_normals(
            nodes, links, normal_node.outputs["Color"], detail_node.outputs["Color"]
        )
        links.new(blended, normal_map.inputs["Color"])
    else:
        links.new(normal_node.outputs["Color"], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(rough_node.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(metal_node.outputs["Color"], bsdf.inputs["Metallic"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])


def constant_image(name: str, size: int, value: float) -> bpy.types.Image:
    image = new_image(name, size, non_color=True)
    image.generated_color = (value, value, value, 1.0)
    return image


def float_image(name: str, size: int) -> bpy.types.Image:
    """A non-colour float image, used to carry geometry data out of a bake."""
    image = bpy.data.images.new(
        name, width=size, height=size, alpha=False, float_buffer=True
    )
    image.colorspace_settings.name = "Non-Color"
    return image


def read_rgb(image: bpy.types.Image) -> np.ndarray:
    """Return an image's RGB channels as a flat (texels, 3) float32 array."""
    width, height = image.size
    buffer = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(buffer)
    return buffer.reshape(-1, 4)[:, :3]


def write_rgb(image: bpy.types.Image, rgb: np.ndarray) -> None:
    """Replace an image's RGB channels, leaving alpha opaque."""
    width, height = image.size
    buffer = np.ones((width * height, 4), dtype=np.float32)
    buffer[:, :3] = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    image.pixels.foreach_set(buffer.reshape(-1))
    image.update()


def emission_material(name: str, build_colour) -> tuple[bpy.types.Material, bpy.types.ShaderNodeTexImage]:
    """Build a material that emits a computed colour, ready for an EMIT bake."""
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    source = build_colour(nodes, links)
    if source is not None:
        links.new(source, emission.inputs["Color"])
    image_node = nodes.new("ShaderNodeTexImage")
    nodes.active = image_node
    return material, image_node


def bake_geometry_maps(
    low: bpy.types.Object, texture_size: int, margin: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[Vector, Vector]]:
    """Bake per-texel position, normal, and UV coverage for the low mesh.

    Cycles reports geometry in Blender *world* space, while the OBJ importer
    keeps COLMAP coordinates in object space and puts the axis conversion in the
    object matrix. Everything is therefore transformed back to object space,
    which is where the COLMAP cameras live.

    Position and normal are encoded into [0, 1] before baking because Cycles
    clamps negative emission, then decoded exactly afterwards.
    """
    matrix = np.array(low.matrix_world, dtype=np.float64)
    linear = matrix[:3, :3]
    translation = matrix[:3, 3]
    if abs(np.linalg.det(linear)) < 1e-12:
        raise RuntimeError("The low mesh has a degenerate world transform")
    inverse_linear = np.linalg.inv(linear)

    count = len(low.data.vertices)
    coordinates = np.empty(count * 3, dtype=np.float32)
    low.data.vertices.foreach_get("co", coordinates)
    coordinates = coordinates.reshape(count, 3).astype(np.float64)
    world_coordinates = coordinates @ linear.T + translation
    minimum = world_coordinates.min(axis=0)
    maximum = world_coordinates.max(axis=0)
    extent = np.maximum(maximum - minimum, 1e-9)

    previous_materials = [slot.material for slot in low.material_slots]

    def build_position(nodes, links):
        geometry = nodes.new("ShaderNodeNewGeometry")
        subtract = nodes.new("ShaderNodeVectorMath")
        subtract.operation = "SUBTRACT"
        subtract.inputs[1].default_value = tuple(float(v) for v in minimum)
        divide = nodes.new("ShaderNodeVectorMath")
        divide.operation = "DIVIDE"
        divide.inputs[1].default_value = tuple(float(v) for v in extent)
        links.new(geometry.outputs["Position"], subtract.inputs[0])
        links.new(subtract.outputs["Vector"], divide.inputs[0])
        return divide.outputs["Vector"]

    def build_normal(nodes, links):
        geometry = nodes.new("ShaderNodeNewGeometry")
        encode = nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        encode.inputs[1].default_value = (0.5, 0.5, 0.5)
        encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        links.new(geometry.outputs["Normal"], encode.inputs[0])
        return encode.outputs["Vector"]

    def build_white(nodes, links):
        del links
        value = nodes.new("ShaderNodeRGB")
        value.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
        return value.outputs[0]

    results = {}
    for key, builder in (
        ("position", build_position),
        ("normal", build_normal),
        ("mask", build_white),
    ):
        material, image_node = emission_material(f"geometry_{key}", builder)
        low.data.materials.clear()
        low.data.materials.append(material)
        image = float_image(f"geometry_{key}", texture_size)
        # Zero margin on the mask keeps coverage honest; position and normal use
        # the real margin so island borders stay usable.
        bake_to_image(
            image, image_node, None, low, "EMIT",
            0 if key == "mask" else margin, 0.0,
        )
        results[key] = read_rgb(image)
        bpy.data.images.remove(image)
        bpy.data.materials.remove(material)

    low.data.materials.clear()
    for material in previous_materials:
        low.data.materials.append(material)

    world_positions = results["position"].astype(np.float64) * extent + minimum
    world_normals = results["normal"].astype(np.float64) * 2.0 - 1.0

    # Back to object space, where the mesh still carries COLMAP coordinates.
    positions = (world_positions - translation) @ inverse_linear.T
    # Normals transform by the inverse transpose, so the inverse of that is the
    # forward matrix transposed.
    normals = world_normals @ linear
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(lengths, 1e-9))

    covered = results["mask"][:, 0] > 0.5
    object_minimum = (minimum - translation) @ inverse_linear.T
    object_maximum = (maximum - translation) @ inverse_linear.T
    bounds = (
        np.minimum(object_minimum, object_maximum),
        np.maximum(object_minimum, object_maximum),
    )
    return positions, normals, covered, bounds


def ply_bounds(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the XYZ bounds of a binary little-endian PLY, or None if unreadable."""
    try:
        with path.open("rb") as handle:
            header = bytearray()
            while True:
                line = handle.readline()
                if not line:
                    return None
                header.extend(line)
                if line.strip() == b"end_header":
                    break
                if len(header) > 1 << 20:
                    return None
            lines = header.decode("ascii", "replace").splitlines()
            if not any(line.startswith("format binary_little_endian") for line in lines):
                return None
            count = 0
            stride = 0
            sizes = {
                "char": 1, "uchar": 1, "int8": 1, "uint8": 1,
                "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
                "int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4, "float32": 4,
                "double": 8, "float64": 8,
            }
            in_vertex = False
            offset = None
            for line in lines:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "element":
                    in_vertex = parts[1] == "vertex"
                    if in_vertex:
                        count = int(parts[2])
                    elif count:
                        break
                elif parts[0] == "property" and in_vertex:
                    if parts[1] == "list":
                        return None
                    if parts[2] == "x":
                        offset = stride
                    stride += sizes.get(parts[1], 0)
            if not count or offset is None or stride == 0:
                return None
            raw = np.frombuffer(handle.read(count * stride), dtype=np.uint8, count=count * stride)
            raw = raw.reshape(count, stride)[:, offset:offset + 12].copy()
            xyz = raw.view("<f4").reshape(count, 3)
            return xyz.min(axis=0), xyz.max(axis=0)
    except (OSError, ValueError):
        return None


def verify_colmap_space(input_path: Path, minimum: np.ndarray, maximum: np.ndarray) -> str:
    """Confirm the imported mesh still sits in COLMAP world coordinates.

    The OBJ import axes and the PLY written next to it must agree, otherwise
    every photo would be projected onto the wrong part of the surface.
    """
    reference = ply_bounds(input_path.with_suffix(".ply"))
    if reference is None:
        return "unverified (no sibling PLY to compare against)"
    span = np.maximum(reference[1] - reference[0], 1e-6)
    drift = max(
        float(np.abs(minimum - reference[0]).max()),
        float(np.abs(maximum - reference[1]).max()),
    )
    if drift > 0.02 * float(span.max()):
        raise RuntimeError(
            "Imported mesh bounds do not match the source PLY: the OBJ import axes "
            f"are not identity. Blender {minimum.tolist()}..{maximum.tolist()} vs "
            f"COLMAP {reference[0].tolist()}..{reference[1].tolist()}"
        )
    return f"verified against {input_path.with_suffix('.ply').name} (max drift {drift:.6f})"


def label_indices_from_colours(colours: np.ndarray) -> np.ndarray:
    """Map per-vertex RGB back to class ids by matching the project palette."""
    palette = np.asarray(SEMANTIC_PALETTE, dtype=np.float32) / 255.0
    # Blender converts imported sRGB vertex colours to linear on load.
    linear = np.where(
        palette <= 0.04045, palette / 12.92, np.power((palette + 0.055) / 1.055, 2.4)
    ).astype(np.float32)
    distances = np.linalg.norm(colours[:, None, :] - linear[None, :, :], axis=2)
    nearest = distances.argmin(axis=1)
    # Anything that is not close to a palette entry is ordinary photographed road.
    nearest[distances.min(axis=1) > 0.02] = 0
    return nearest.astype(np.int32)


def bake_label_map(
    high: bpy.types.Object,
    low: bpy.types.Object,
    image_node: bpy.types.ShaderNodeTexImage,
    texture_size: int,
    margin: int,
    cage_extrusion: float,
) -> tuple[bpy.types.Image, dict[str, int]]:
    """Bake the semantic classes from the high mesh into their own mask image."""
    colours_attribute = high.data.color_attributes
    if not colours_attribute:
        raise RuntimeError("The high mesh has no colour attribute to read labels from")
    attribute = colours_attribute.active_color or colours_attribute[0]
    if attribute.domain != "POINT":
        raise RuntimeError(
            f"Expected per-vertex colours for label recovery, got {attribute.domain}"
        )
    count = len(attribute.data)
    raw = np.empty(count * 4, dtype=np.float32)
    attribute.data.foreach_get("color", raw)
    labels = label_indices_from_colours(raw.reshape(count, 4)[:, :3])

    palette = np.asarray(SEMANTIC_PALETTE, dtype=np.float32) / 255.0
    label_rgba = np.ones((count, 4), dtype=np.float32)
    label_rgba[:, :3] = palette[labels]
    target = high.data.color_attributes.new("label_rgb", "FLOAT_COLOR", "POINT")
    target.data.foreach_set("color", label_rgba.reshape(-1))

    previous_materials = [slot.material for slot in high.material_slots]

    def build_label(nodes, links):
        del links
        node = nodes.new("ShaderNodeVertexColor")
        node.layer_name = "label_rgb"
        return node.outputs["Color"]

    material, _ = emission_material("semantic_labels", build_label)
    high.data.materials.clear()
    high.data.materials.append(material)

    image = new_image("Label", texture_size, non_color=True)
    bake_to_image(image, image_node, high, low, "EMIT", margin, cage_extrusion)

    high.data.materials.clear()
    for item in previous_materials:
        high.data.materials.append(item)
    bpy.data.materials.remove(material)
    high.data.color_attributes.remove(target)

    counts = np.bincount(labels, minlength=len(SEMANTIC_PALETTE))
    summary = {
        "background": int(counts[0]),
        "crack": int(counts[1]),
        "joint": int(counts[2]),
        "patching": int(counts[3]),
    }
    return image, summary


def dilate_mask(mask: np.ndarray, size: int, steps: int) -> np.ndarray:
    """Grow a texel mask outwards by whole texels, without wrapping the atlas."""
    grid = mask.reshape(size, size).copy()
    for _ in range(max(0, steps)):
        grown = grid.copy()
        grown[:-1, :] |= grid[1:, :]
        grown[1:, :] |= grid[:-1, :]
        grown[:, :-1] |= grid[:, 1:]
        grown[:, 1:] |= grid[:, :-1]
        if np.array_equal(grown, grid):
            break
        grid = grown
    return grid.reshape(-1)


def inpaint_uv(
    colour: np.ndarray,
    covered: np.ndarray,
    island: np.ndarray,
    size: int,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Grow photographed colour outwards into uncovered UV-island texels.

    Without this, a texel no camera saw keeps its vertex-colour fallback, which
    on a semantic vertex is a flat class colour. Those flat patches would be
    baked straight back into BaseColor, undoing the point of photo texturing.
    """
    image = colour.reshape(size, size, 3).copy()
    have = covered.reshape(size, size).copy()
    want = island.reshape(size, size) & ~have
    filled = 0
    for _ in range(max(0, steps)):
        if not want.any():
            break
        total = np.zeros((size, size, 3), dtype=np.float32)
        count = np.zeros((size, size), dtype=np.float32)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            source = slice(1, None) if shift == 1 else slice(None, -1)
            target = slice(None, -1) if shift == 1 else slice(1, None)
            if axis == 0:
                total[target, :] += image[source, :] * have[source, :, None]
                count[target, :] += have[source, :]
            else:
                total[:, target] += image[:, source] * have[:, source, None]
                count[:, target] += have[:, source]
        step_mask = want & (count > 0)
        if not step_mask.any():
            break
        image[step_mask] = total[step_mask] / count[step_mask][:, None]
        have |= step_mask
        want &= ~step_mask
        filled += int(step_mask.sum())
    if filled:
        print(f"Inpainted {filled:,} texels the cameras never saw", flush=True)
    return image.reshape(-1, 3), have.reshape(-1)


def photo_image_loader(images_dir: Path):
    """Return a loader giving linear-light RGB arrays with row 0 at the image top."""

    def load(frame):
        path = images_dir / frame.name
        if not path.exists():
            return None
        image = bpy.data.images.load(str(path), check_existing=False)
        try:
            image.colorspace_settings.name = "sRGB"
            width, height = image.size
            buffer = np.empty(width * height * 4, dtype=np.float32)
            # Blender returns linear values for an sRGB-tagged image.
            image.pixels.foreach_get(buffer)
        finally:
            bpy.data.images.remove(image)
        # Blender stores images bottom-up; COLMAP pixel rows start at the top.
        return np.ascontiguousarray(buffer.reshape(height, width, 4)[::-1, :, :3])

    return load


def detail_height_loader(detail_dir: Path, files: dict[str, str]):
    """Return a loader giving each frame's detail residual as a 3-channel array.

    The residual rides the same projection machinery as the photographs, so it
    is packed like an image. Pixels the residual could not be computed for are
    zeroed rather than excluded, which biases the result towards no detail.
    """

    def load(frame):
        name = files.get(frame.name)
        if name is None:
            return None
        path = detail_dir / "residual" / name
        if not path.exists():
            return None
        with np.load(path) as handle:
            residual = handle["residual"].astype(np.float32)
            valid = handle["valid"].astype(bool)
        residual = np.where(valid, residual, 0.0)
        return np.repeat(residual[:, :, None], 3, axis=2)

    return load


def detail_normal_map(
    args: argparse.Namespace,
    positions: np.ndarray,
    normals: np.ndarray,
    covered: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Bake inferred fine relief into a tangent-space normal map."""
    from colmap_model import read_cameras, read_frames
    from detail_normal import encode_normal, height_to_tangent_normal, texel_world_step
    from photo_texture import ProjectionSettings, project_photos

    manifest = json.loads(
        (args.detail_dir / "detail_manifest.json").read_text(encoding="utf-8")
    )
    files = manifest.get("files", {})
    if not files:
        raise RuntimeError(f"{args.detail_dir} lists no residual maps")

    cameras = read_cameras(args.photo_sparse_dir / "cameras.bin")
    frames = read_frames(args.photo_sparse_dir / "images.bin")
    frames = [frame for frame in frames if frame.name in files]
    if not frames:
        raise RuntimeError("No frame in the COLMAP model has a residual map")

    settings = ProjectionSettings(
        max_cameras=args.photo_max_cameras,
        min_cosine=math.cos(math.radians(args.photo_min_angle_deg)),
        cosine_exponent=args.photo_cosine_exponent,
        border_margin_px=args.photo_border_margin,
        max_distance=args.photo_max_distance,
        occlusion=not args.photo_no_occlusion,
        occlusion_scale=max(1, args.photo_occlusion_scale),
        occlusion_tolerance=args.photo_occlusion_tolerance,
    )
    selected = np.nonzero(covered)[0]
    print(
        f"Detail relief from {len(frames)} residual maps over "
        f"{len(selected):,} texels",
        flush=True,
    )
    sampled, view_count, report = project_photos(
        positions[selected],
        normals[selected],
        frames,
        cameras,
        detail_height_loader(args.detail_dir, files),
        settings=settings,
    )

    height = np.zeros(len(positions), dtype=np.float32)
    contributed = view_count > 0
    height[selected[contributed]] = sampled[contributed, 0]

    size = args.texture_size
    step = texel_world_step(positions, covered, size)
    normal, gain = height_to_tangent_normal(
        height.reshape(size, size),
        covered.reshape(size, size),
        step,
        args.detail_strength,
        args.detail_max_tilt_deg,
        args.detail_auto_percentile,
    )

    tilt = np.degrees(np.arccos(np.clip(normal[..., 2], -1.0, 1.0)))
    tilt_active = tilt.reshape(-1)[covered]
    tilt_active = tilt_active[tilt_active > 0.01]
    magnitude = np.abs(height[covered])
    stats = {
        "source": str(args.detail_dir),
        "sigma_px": manifest.get("summary", {}).get("sigma_px"),
        "strength": args.detail_strength,
        "max_tilt_deg": args.detail_max_tilt_deg,
        "auto_percentile": args.detail_auto_percentile,
        "applied_gain": round(float(gain), 6),
        "residual_maps_used": report.cameras_used,
        "texels_with_detail": int(contributed.sum()),
        "mean_abs_height_colmap_units": round(float(magnitude.mean()), 8) if len(magnitude) else 0.0,
        "p99_abs_height_colmap_units": round(float(np.percentile(magnitude, 99)), 8) if len(magnitude) else 0.0,
        "median_texel_world_step": round(float(np.median(step)), 8),
        "tilt_deg_p50": round(float(np.median(tilt_active)), 3) if len(tilt_active) else 0.0,
        "tilt_deg_p95": round(float(np.percentile(tilt_active, 95)), 3) if len(tilt_active) else 0.0,
        "tilt_deg_max": round(float(tilt_active.max()), 3) if len(tilt_active) else 0.0,
        "relief_is": "inferred from appearance, not measured",
    }
    print(json.dumps(stats, indent=2), flush=True)
    return encode_normal(normal).reshape(-1, 3), stats


def photo_base_color(
    args: argparse.Namespace,
    positions: np.ndarray,
    normals: np.ndarray,
    covered: np.ndarray,
    fallback: np.ndarray,
    bake_margin: int,
) -> tuple[np.ndarray, dict]:
    """Replace the vertex-colour BaseColor with colour projected from the photos."""
    from colmap_model import read_cameras, read_frames
    from photo_texture import ProjectionSettings, project_photos

    sparse_dir = args.photo_sparse_dir
    cameras = read_cameras(sparse_dir / "cameras.bin")
    frames = read_frames(sparse_dir / "images.bin")
    unsupported = {
        camera.model for camera in cameras.values()
    } - {
        "SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"
    }
    if unsupported:
        raise RuntimeError(f"Unsupported COLMAP camera models: {sorted(unsupported)}")

    settings = ProjectionSettings(
        max_cameras=args.photo_max_cameras,
        min_cosine=math.cos(math.radians(args.photo_min_angle_deg)),
        cosine_exponent=args.photo_cosine_exponent,
        border_margin_px=args.photo_border_margin,
        max_distance=args.photo_max_distance,
        occlusion=not args.photo_no_occlusion,
        occlusion_scale=max(1, args.photo_occlusion_scale),
        occlusion_tolerance=args.photo_occlusion_tolerance,
    )
    selected = np.nonzero(covered)[0]
    print(
        f"Photo texturing {len(selected):,} covered texels against {len(frames)} frames",
        flush=True,
    )
    colour, view_count, report = project_photos(
        positions[selected],
        normals[selected],
        frames,
        cameras,
        photo_image_loader(args.photo_images_dir),
        settings=settings,
    )

    result = fallback.copy()
    contributed = view_count > 0
    result[selected[contributed]] = colour[contributed]

    photographed = np.zeros(len(positions), dtype=bool)
    photographed[selected[contributed]] = True
    # The BaseColor bake dilates past the UV islands, so the rim it writes also
    # has to be repainted or it keeps the flat class colour of the fallback.
    paint_target = dilate_mask(covered, args.texture_size, bake_margin + 1)
    result, photographed = inpaint_uv(
        result, photographed, paint_target, args.texture_size, args.photo_inpaint_steps
    )

    stats = {
        "cameras_considered": report.cameras_considered,
        "cameras_used": report.cameras_used,
        "texels_in_atlas": int(len(positions)),
        "texels_in_uv_islands": int(len(selected)),
        "texels_from_photos": int(contributed.sum()),
        "photo_coverage_fraction": round(
            float(contributed.sum()) / max(1, len(selected)), 6
        ),
        "texels_after_inpaint": int((photographed & covered).sum()),
        "coverage_after_inpaint": round(
            float((photographed & covered).sum()) / max(1, len(selected)), 6
        ),
        "inpaint_steps": args.photo_inpaint_steps,
        "mean_views_per_texel": round(report.mean_views_per_texel, 3),
        "min_view_angle_deg": args.photo_min_angle_deg,
        "cosine_exponent": args.photo_cosine_exponent,
        "occlusion_test": not args.photo_no_occlusion,
    }
    print(json.dumps(stats, indent=2), flush=True)
    return result, stats


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [
        output_dir / "mesh_textured.obj",
        output_dir / "mesh_textured.glb",
        output_dir / "asset.blend",
        output_dir / "BaseColor.png",
        output_dir / "Normal.png",
        output_dir / "AO.png",
        output_dir / "Roughness.png",
        output_dir / "Metallic.png",
        output_dir / "asset_summary.json",
    ]
    if args.label_map:
        expected.append(output_dir / "Label.png")
    if args.detail_dir is not None:
        expected.append(output_dir / "Normal_detail.png")
    existing = [path for path in expected if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")
    if args.texture_size == 16384:
        print("WARNING: 16K baking can consume several GB of RAM per tile", flush=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    high = import_obj(input_path)
    high.name = "high_source"
    make_vertex_color_material(high)
    high_vertices = len(high.data.vertices)
    high_faces = len(high.data.polygons)

    low = high.copy()
    low.data = high.data.copy()
    bpy.context.scene.collection.objects.link(low)
    low.name = "road_asset"
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    clean_low_mesh(low, args)
    uv_fill, uv_margin = unwrap(
        low,
        args.texture_size,
        args.uv_island_margin,
        args.uv_angle_limit,
        args.uv_min_fill,
    )
    # A dilation wider than the gutter would paint over the neighbouring island.
    bake_margin = max(0, min(args.bake_margin, int(uv_margin)))
    low_vertices = len(low.data.vertices)
    low_faces = len(low.data.polygons)

    corners = [low.matrix_world @ Vector(corner) for corner in low.bound_box]
    minimum = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    maximum = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    diagonal = (maximum - minimum).length
    cage_extrusion = args.cage_extrusion or max(diagonal * 0.0005, 1e-5)

    material, image_node = make_bake_material(low)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.render.bake.target = "IMAGE_TEXTURES"

    base = new_image("BaseColor", args.texture_size)
    bake_to_image(base, image_node, high, low, "DIFFUSE", bake_margin, cage_extrusion)
    vertex_base_color = read_rgb(base)

    base_color_source = (
        "input mesh vertex RGB (original RGB with semantic overlay)"
    )
    photo_stats: dict | None = None
    detail_stats: dict | None = None
    detail_image: bpy.types.Image | None = None
    space_check: str | None = None
    if args.photo_scene is not None:
        positions, normals, covered, bounds = bake_geometry_maps(
            low, args.texture_size, bake_margin
        )
        space_check = verify_colmap_space(input_path, bounds[0], bounds[1])
        print(f"COLMAP world space: {space_check}", flush=True)
        photo_color, photo_stats = photo_base_color(
            args, positions, normals, covered, vertex_base_color, bake_margin
        )
        write_rgb(base, photo_color)
        base_color_source = (
            f"source photographs projected from {args.photo_images_dir}"
        )
        if args.detail_dir is not None:
            detail_rgb, detail_stats = detail_normal_map(
                args, positions, normals, covered
            )
            detail_image = new_image("Normal_detail", args.texture_size, non_color=True)
            write_rgb(detail_image, detail_rgb)
            save_image(detail_image, output_dir / "Normal_detail.png")
    save_image(base, output_dir / "BaseColor.png")

    normal = new_image("Normal", args.texture_size, non_color=True)
    bake_to_image(normal, image_node, high, low, "NORMAL", bake_margin, cage_extrusion)
    save_image(normal, output_dir / "Normal.png")

    ao = new_image("AO", args.texture_size, non_color=True)
    bake_to_image(ao, image_node, None, low, "AO", bake_margin, 0.0)
    save_image(ao, output_dir / "AO.png")

    label_counts: dict[str, int] | None = None
    if args.label_map:
        label_image, label_counts = bake_label_map(
            high, low, image_node, args.texture_size, bake_margin, cage_extrusion
        )
        save_image(label_image, output_dir / "Label.png")
        print(json.dumps({"label_vertices": label_counts}, indent=2), flush=True)

    roughness = constant_image("Roughness", args.texture_size, args.roughness)
    metallic = constant_image("Metallic", args.texture_size, 0.0)
    save_image(roughness, output_dir / "Roughness.png")
    save_image(metallic, output_dir / "Metallic.png")
    configure_pbr_material(material, base, normal, roughness, metallic, detail_image)

    high.hide_render = True
    high.hide_set(True)
    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.wm.obj_export(
        filepath=str(output_dir / "mesh_textured.obj"),
        export_selected_objects=True,
        export_uv=True,
        export_normals=True,
        export_colors=False,
        export_materials=True,
        export_pbr_extensions=True,
        export_triangulated_mesh=True,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        path_mode="COPY",
    )
    bpy.ops.export_scene.gltf(
        filepath=str(output_dir / "mesh_textured.glb"),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "asset.blend"))

    payload = {
        "input": str(input_path),
        "high_vertices": high_vertices,
        "high_triangles": high_faces,
        "output_vertices": low_vertices,
        "output_triangles": low_faces,
        "texture_size": args.texture_size,
        "fill_hole_sides": args.fill_hole_sides,
        "voxel_size": args.voxel_size,
        "target_faces": args.target_faces,
        "cage_extrusion": cage_extrusion,
        "uv_fill_fraction": round(uv_fill, 6),
        "uv_texels_used": int(uv_fill * args.texture_size * args.texture_size),
        "uv_island_margin_px": uv_margin,
        "uv_angle_limit_deg": args.uv_angle_limit,
        "bake_margin_px": bake_margin,
        "base_color_source": base_color_source,
        "pbr_maps": ["BaseColor", "Normal", "AO", "Roughness", "Metallic"]
        + (["Label"] if args.label_map else [])
        + (["Normal_detail"] if args.detail_dir is not None else []),
    }
    if photo_stats is not None:
        payload["photo_texture"] = photo_stats
        payload["colmap_space_check"] = space_check
    if detail_stats is not None:
        payload["detail_normal"] = detail_stats
    if label_counts is not None:
        payload["label_vertices"] = label_counts
    (output_dir / "asset_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
