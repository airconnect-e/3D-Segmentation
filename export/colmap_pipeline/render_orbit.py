"""render_orbit.py - orbit-flythrough video from a point-cloud .ply (Open3D).
Uses the LEGACY Open3D Visualizer (works headless on Windows where the
Filament OffscreenRenderer fails).

Usage:
    python render_orbit.py fused.ply out_frames_dir [voxel] [n_frames]
Then:  ffmpeg -framerate 30 -i out_frames_dir/f_%05d.png -c:v libx264 -pix_fmt yuv420p out.mp4

Needs: pip install open3d numpy
"""
import os, sys
import numpy as np
import open3d as o3d

PLY = sys.argv[1] if len(sys.argv) > 1 else "fused.ply"
OUT = sys.argv[2] if len(sys.argv) > 2 else "orbit_frames"
VOXEL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0     # 0 = auto (scale/2000)
N_ORBIT = int(sys.argv[4]) if len(sys.argv) > 4 else 600
W, H, FOV = 1600, 900, 60.0

os.makedirs(OUT, exist_ok=True)
pcd = o3d.io.read_point_cloud(PLY)
print("raw points:", len(pcd.points))
P0 = np.asarray(pcd.points)
scale = float(np.linalg.norm(np.percentile(P0, 98, 0) - np.percentile(P0, 2, 0)))
if VOXEL <= 0:
    VOXEL = scale / 2000.0
pcd = pcd.voxel_down_sample(VOXEL)
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.5)
P = np.asarray(pcd.points)
lo, hi = np.percentile(P, [1.5, 98.5], axis=0)
pcd = pcd.select_by_index(np.where(np.all((P >= lo) & (P <= hi), axis=1))[0])
P = np.asarray(pcd.points)
print("render points:", len(P), "voxel:", round(VOXEL, 5))

c = np.median(P, 0)
_, _, Vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
e1, e2, up = Vt[0], Vt[1], Vt[2]
sc = float(np.linalg.norm(np.percentile(P, 97, 0) - np.percentile(P, 3, 0))) / 2
radius, height = 1.1 * sc, 1.1 * sc

def lookat_c2w(eye, tgt, upv):
    f = tgt - eye; f /= np.linalg.norm(f) + 1e-9
    x = np.cross(-upv, f); x /= np.linalg.norm(x) + 1e-9
    y = np.cross(f, x); y /= np.linalg.norm(y) + 1e-9
    T = np.eye(4); T[:3, :3] = np.stack([x, y, f], 1); T[:3, 3] = eye
    return T

fy = (H / 2.0) / np.tan(np.deg2rad(FOV) / 2.0)
intr = o3d.camera.PinholeCameraIntrinsic(W, H, fy, fy, W/2-0.5, H/2-0.5)
vis = o3d.visualization.Visualizer(); vis.create_window(visible=False, width=W, height=H)
vis.add_geometry(pcd)
opt = vis.get_render_option(); opt.background_color = np.array([0.16]*3); opt.point_size = 2.0
ctr = vis.get_view_control()
for j in range(N_ORBIT):
    th = 2*np.pi*j/N_ORBIT
    eye = c + radius*(np.cos(th)*e1 + np.sin(th)*e2) + height*up
    p = o3d.camera.PinholeCameraParameters(); p.intrinsic = intr
    p.extrinsic = np.linalg.inv(lookat_c2w(eye, c, up))
    ctr.convert_from_pinhole_camera_parameters(p, allow_arbitrary=True)
    vis.poll_events(); vis.update_renderer()
    vis.capture_screen_image(os.path.join(OUT, f"f_{j:05d}.png"), do_render=True)
vis.destroy_window()
print("DONE ->", OUT)
