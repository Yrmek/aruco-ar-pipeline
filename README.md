# Camera Calibration & Real-Time ArUco AR Pipeline

Python / OpenCV pipeline for camera calibration with reprojection error evaluation, real-time distortion correction, and 3D pose tracking over an ArUco `GridBoard` with animated low-poly `.obj` model rendering.

## Components

- **`calibrate_camera.py`** — Chessboard (`9x6`, 25 mm) frame capture with sub-pixel corner refinement (`cv2.cornerSubPix`), intrinsic & distortion estimation (`cv2.calibrateCamera`), mean L2 reprojection error calculation, and live side-by-side undistortion preview with per-frame `solvePnP` reprojection error.
  - Precomputed calibration in `data/calib_data.npz` (90 frames, 1920x1080, mean reprojection error `0.0694 px`).
- **`ar_render.py`** — Real-time `DICT_6X6_1000` ArUco `2x2` `GridBoard` detection, 3D pose estimation via `board.matchImagePoints` + `cv2.solvePnP`, and software rendering of animated `.obj` meshes (`trimesh`) using painter's algorithm depth sorting and depth shading.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Preview live undistortion using saved calibration (add --recalibrate to capture new frames)
python calibrate_camera.py --camera 0

# Run real-time ArUco AR renderer with animated 3D model
python ar_render.py --camera 0 --model models/pig.obj

# Render stationary model
python ar_render.py --camera 0 --model models/karambit.obj --no-animate
```
