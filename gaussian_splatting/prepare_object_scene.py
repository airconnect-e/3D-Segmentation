"""Turn a COLMAP image_undistorter workspace into a gsplat scene directory.

gsplat's COLMAP parser wants ``images/`` and ``sparse/0/``, plus
``images_<factor>/`` holding the same files downscaled when training below
full resolution. The undistorted workspace already has PINHOLE cameras, so
gsplat never remaps distortion per image. ``images/`` becomes a directory
junction to the workspace instead of a copy (7 GB of 4K PNG for the cabinet
capture); only the downscaled set is written.

``--exclude`` deregisters images SfM placed wrongly (a regex on their names),
so gsplat neither trains on nor validates against them.

``--dense`` takes the COLMAP dense workspace of the same reconstruction and
writes two training aids next to the scene. ``depth_prior/`` holds each
registered image's geometric MVS depth map in the layout ``depth/depth_prior.py``
serves to ``--depth-loss``. ``dense_init/`` holds ``fused.ply`` as the arrays
``--init-type dense`` reads, less the points only excluded images saw. Both stay
in raw COLMAP units: the trainer applies its own normalisation.

    python -I gaussian_splatting/prepare_object_scene.py \
        --undistorted data/box_capture/texture_ws --output data/box_capture/gs_scene --factor 2
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# python -I leaves the script's own directory off sys.path.
sys.path[:0] = [str(ROOT / "asset_pipeline"), str(ROOT / "gaussian_splatting")]

from colmap_model import read_cameras, read_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--undistorted", type=Path, required=True,
                        help="image_undistorter output with images/ and sparse/.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2,
                        help="Downscale for images_<factor>/; 1 writes none.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exclude", default="",
                        help="Regex of misregistered image names to deregister from sparse/0.")
    parser.add_argument("--dense", type=Path,
                        help="COLMAP dense workspace of the same model: writes depth_prior/ and dense_init/.")
    args = parser.parse_args()
    for sub in ("images", "sparse/cameras.bin", "sparse/images.bin", "sparse/points3D.bin"):
        if not (args.undistorted / sub).exists():
            parser.error(f"--undistorted has no {sub}")
    if args.dense:
        for sub in ("stereo/depth_maps", "fused.ply", "sparse/cameras.bin", "sparse/images.bin"):
            if not (args.dense / sub).exists():
                parser.error(f"--dense has no {sub}")
        if args.exclude and not (args.dense / "fused.ply.vis").exists():
            parser.error("--exclude with --dense needs fused.ply.vis")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.factor < 1:
        parser.error("--factor must be at least 1")
    return args


def read_colmap_array(path: Path) -> np.ndarray:
    """A COLMAP dense map: an ASCII "width&height&channels&" header, then column-major float32."""
    raw = path.read_bytes()
    end = 0
    for _ in range(3):
        end = raw.index(b"&", end) + 1
    width, height, channels = (int(value) for value in raw[:end - 1].split(b"&"))
    data = np.frombuffer(raw[end:], dtype=np.float32)
    return data.reshape((width, height, channels), order="F").transpose(1, 0, 2).squeeze().copy()


def check_same_model(dense: Path, undistorted: Path) -> None:
    """The prior maps dense pixels onto training pixels by scale alone, so poses and intrinsics must agree."""
    poses = {frame.name: frame for frame in read_frames(undistorted / "sparse" / "images.bin")}
    for frame in read_frames(dense / "sparse" / "images.bin"):
        other = poses.get(frame.name)
        if other is not None and not np.allclose(frame.center, other.center, atol=1e-6):
            raise ValueError(f"--dense is not the same reconstruction: {frame.name} moved")
    small = read_cameras(dense / "sparse" / "cameras.bin")
    large = read_cameras(undistorted / "sparse" / "cameras.bin")
    for camera_id, camera in small.items():
        full = large[camera_id]
        scale = np.array([full.width / camera.width, full.height / camera.height] * 2)
        if not np.allclose(np.array(camera.pinhole()) * scale, full.pinhole(), rtol=0.005):
            raise ValueError(f"--dense camera {camera_id} is not a uniform downscale of the training camera")


def write_depth_prior(dense: Path, names: list[str], out: Path) -> None:
    (out / "aligned").mkdir(parents=True)
    files, valid_fraction = {}, []
    for name in names:
        source = dense / "stereo" / "depth_maps" / f"{name}.geometric.bin"
        if not source.exists():
            continue
        depth = read_colmap_array(source)
        np.savez_compressed(out / "aligned" / f"{Path(name).stem}.npz", depth=depth, valid=depth > 0)
        files[name] = f"aligned/{Path(name).stem}.npz"
        valid_fraction.append(float((depth > 0).mean()))
    summary = {"source": str(dense), "kind": "COLMAP geometric depth, COLMAP units",
               "maps": len(files), "registered_images": len(names),
               "valid_fraction_median": float(np.median(valid_fraction)) if files else 0.0}
    (out / "alignment_report.json").write_text(json.dumps({"aligned_files": files, "summary": summary}, indent=1))
    print(f"depth_prior/: {len(files)} of {len(names)} images have a geometric depth map", flush=True)


def write_dense_init(dense: Path, exclude: str, out: Path) -> None:
    from prepare_dense_init import SOURCE_DTYPE, read_binary_ply
    from prepare_object_mesh import seen_only_by

    cloud, count = read_binary_ply(dense / "fused.ply", SOURCE_DTYPE)
    keep = ~seen_only_by(dense / "fused.ply", exclude)[0] if exclude else np.ones(count, dtype=bool)
    out.mkdir()
    for file_name, fields, dtype in (("xyz.npy", ("x", "y", "z"), np.float32),
                                     ("rgb.npy", ("red", "green", "blue"), np.uint8),
                                     ("normals.npy", ("nx", "ny", "nz"), np.float32)):
        np.save(out / file_name, np.stack([np.asarray(cloud[field])[keep] for field in fields], 1).astype(dtype))
    print(f"dense_init/: {int(keep.sum()):,} of {count:,} fused points", flush=True)


def main() -> None:
    args = parse_args()
    source = args.undistorted.resolve()
    out = args.output.resolve()
    if args.dense:
        check_same_model(args.dense.resolve(), source)
    (out / "sparse" / "0").mkdir(parents=True)
    for model_file in sorted((source / "sparse").glob("*.bin")):
        shutil.copy2(model_file, out / "sparse" / "0" / model_file.name)
    if args.exclude:
        import pycolmap

        pattern = re.compile(args.exclude)
        model = pycolmap.Reconstruction(str(out / "sparse" / "0"))
        frame_ids = {image.frame_id for image in model.images.values() if pattern.search(image.name)}
        for frame_id in frame_ids:
            model.deregister_frame(frame_id)
        model.write(str(out / "sparse" / "0"))
        print(f"--exclude: deregistered {len(frame_ids)} frames, {model.num_reg_images()} remain",
              flush=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(out / "images"), str(source / "images")],
                   check=True, capture_output=True)
    if args.dense:
        names = sorted(frame.name for frame in read_frames(out / "sparse" / "0" / "images.bin"))
        write_depth_prior(args.dense.resolve(), names, out / "depth_prior")
        write_dense_init(args.dense.resolve(), args.exclude, out / "dense_init")

    names = sorted(path.name for path in (source / "images").iterdir() if path.is_file())
    print(f"{len(names)} images; sparse/0 copied; images/ -> {source / 'images'}", flush=True)
    if args.factor == 1:
        return
    resized = out / f"images_{args.factor}"
    resized.mkdir()

    def shrink(name: str) -> None:
        image = cv2.imread(str(source / "images" / name), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"Cannot read {name}")
        # Same rounding as gsplat's own _resize_image_folder.
        size = (int(round(image.shape[1] / args.factor)), int(round(image.shape[0] / args.factor)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        # PNG: gsplat re-resizes a .jpg folder from scratch instead of using it.
        if not cv2.imwrite(str(resized / (Path(name).stem + ".png")), small, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f"Cannot write {name}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(shrink, names), start=1):
            if done % 100 == 0:
                print(f"  {done}/{len(names)} downscaled", flush=True)
    print(f"images_{args.factor}/ written", flush=True)


if __name__ == "__main__":
    main()
