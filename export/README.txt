fused_dense.ply + COLMAP model  (VID_20260610_143455, rectangle walk)
=====================================================================

CONTENTS
  fused_dense.ply         COLMAP dense MVS point cloud, 45,932,441 points, XYZ+RGB+normals (binary PLY)
  sparse/0/               COLMAP sparse model that fused_dense.ply was built from
                          (SAME coordinate frame as the .ply)
  images/                 992 UNDISTORTED images (1280x719, PINHOLE) referenced by the model.
                          Use THESE (not the original 1920x1080) for dense MVS / 3DGS / NeRF /
                          texturing / COLMAP GUI - names + intrinsics match sparse/0.

sparse/0/  (COLMAP 4.x format)
  cameras.bin / .txt      camera intrinsics. 1 camera, model = PINHOLE, 1280x719,
                          fx=730.27 fy=729.84 cx=640 cy=359.5  (undistorted)
  frames.bin / .txt       ***CAMERA POSES***  992 frames.
                          Each line: FRAME_ID RIG_ID  QW QX QY QZ TX TY TZ  NUM_DATA_IDS [SENSOR_TYPE SENSOR_ID DATA_ID]...
                          (QW..TZ = rig_from_world = world->camera transform; DATA_ID = image_id in images.*)
  images.bin              per-image 2D keypoints + track links (which 3D point each keypoint maps to).
                          ~6112 observations/image. (.txt not included: 542 MB; regenerate below)
  points3D.bin            1,055,967 3D points, each with XYZ, RGB, error, and TRACK
                          (list of (image_id, keypoint_idx) that observe it). (.txt = 160 MB; regenerate below)
  rigs.bin / .txt         rig calibration (single-camera rig)

IMPORTANT - COLMAP 4.x vs old format
  The classic COLMAP layout stored the camera POSE inside images.txt. COLMAP 4.x
  (used here) moved poses to frames.txt (rig/frame data model). So:
     poses      -> frames.bin/.txt
     keypoints  -> images.bin/.txt
     3D+tracks  -> points3D.bin/.txt

REGENERATE THE MISSING .txt (images.txt / points3D.txt) IF NEEDED
  colmap model_converter --input_path sparse/0 --output_path sparse/0 --output_type TXT

READ IN PYTHON
  pip install pycolmap
  import pycolmap
  rec = pycolmap.Reconstruction("sparse/0")
  print(rec.summary())
  for image_id, im in rec.images.items():
      cam_from_world = im.cam_from_world        # pose (world->camera)
  for pid, p in rec.points3D.items():
      xyz, rgb, track = p.xyz, p.color, p.track

PROVENANCE
  Source video : example/VID_20260610_143455.mp4  (sampled every 2nd frame @ fps10 -> 992 imgs)
  Pipeline     : COLMAP 4.1 SfM (exhaustive match + global BA) -> undistort(1280) ->
                 patch_match_stereo (geom) -> stereo_fusion (relaxed: min_num_pixels=2,
                 max_reproj_error=3, max_depth_error=0.02, max_normal_error=25)
  Trajectory   : rectangular loop, ~8.5 x 5.7 m, start-end gap ~0.93 m (real capture offset)
