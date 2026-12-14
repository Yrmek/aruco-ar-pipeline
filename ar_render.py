import argparse
import math
import time

import cv2
import numpy as np
import trimesh


def load_and_scale_mesh(filepath: str, target_size: float) -> trimesh.Trimesh:
    mesh = trimesh.load(filepath, force="mesh")

    min_bounds, max_bounds = mesh.bounds
    center = (min_bounds + max_bounds) / 2.0
    center[2] = min_bounds[2]
    mesh.apply_translation(-center)

    max_dim = max(mesh.extents)
    if max_dim > 0:
        mesh.apply_scale(target_size / max_dim)

    rotation_matrix = trimesh.transformations.rotation_matrix(
        angle=np.radians(270),
        direction=[1, 0, 0],
        point=[0, 0, 0],
    )
    mesh.apply_transform(rotation_matrix)
    return mesh


def draw_3d_model(
    img: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    mtx: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    rmat, _ = cv2.Rodrigues(rvec)
    v_cam = (rmat @ vertices.T + tvec).T

    imgpts, _ = cv2.projectPoints(vertices, rvec, tvec, mtx, dist)
    imgpts = np.int32(imgpts).reshape(-1, 2)

    face_z = v_cam[faces, 2].mean(axis=1)
    sorted_faces_idx = np.argsort(face_z)[::-1]
    total_faces = max(len(sorted_faces_idx), 1)

    for i, idx in enumerate(sorted_faces_idx):
        pts2d = imgpts[faces[idx]]
        shade = 0.5 + 0.5 * (i / total_faces)

        b = int(180 * shade)
        g = int(105 * shade)
        r = int(255 * shade)

        cv2.fillPoly(img, [pts2d], (b, g, r))
        cv2.polylines(img, [pts2d], True, (max(0, b - 30), max(0, g - 30), max(0, r - 30)), 1)

    return img


def main():
    parser = argparse.ArgumentParser(description="Real-time ArUco GridBoard 3D model AR renderer")
    parser.add_argument("--camera", default="0", help="Camera index or stream URL")
    parser.add_argument("--calib", default="data/calib_data.npz", help="Path to camera calibration .npz")
    parser.add_argument("--model", default="models/pig.obj", help="Path to low-poly .obj model")
    parser.add_argument("--marker-size", type=float, default=0.075, help="ArUco marker size in meters")
    parser.add_argument("--separation", type=float, default=0.20, help="Marker separation in meters")
    parser.add_argument("--anim-radius", type=float, default=0.10, help="Circular orbit radius in meters")
    parser.add_argument("--anim-speed", type=float, default=2.0, help="Angular velocity in rad/s")
    parser.add_argument("--no-animate", action="store_true", help="Render model stationary at board center")
    args = parser.parse_args()

    with np.load(args.calib, allow_pickle=True) as data:
        mtx = data["mtx"]
        dist = data["dist"]

    board_size = 2 * args.marker_size + args.separation
    center_x = board_size / 2.0
    center_y = board_size / 2.0

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    board = cv2.aruco.GridBoard(
        size=(2, 2),
        markerLength=args.marker_size,
        markerSeparation=args.separation,
        dictionary=aruco_dict,
    )

    mesh = load_and_scale_mesh(args.model, args.marker_size * 2.0)
    model_vertices = np.float32(mesh.vertices)
    model_faces = np.asarray(mesh.faces)

    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.camera}")

    start_time = time.time()
    yaw_offset = -math.pi / 2.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.no_animate:
                current_vertices = model_vertices + np.array([center_x, center_y, 0.0], dtype=np.float32)
            else:
                t = time.time() - start_time
                dyn_x = center_x + args.anim_radius * math.cos(t * args.anim_speed)
                dyn_y = center_y + args.anim_radius * math.sin(t * args.anim_speed)
                dx = -args.anim_radius * args.anim_speed * math.sin(t * args.anim_speed)
                dy = args.anim_radius * args.anim_speed * math.cos(t * args.anim_speed)
                yaw = math.atan2(dy, dx) + yaw_offset

                cos_y, sin_y = math.cos(yaw), math.sin(yaw)
                rot_z = np.array(
                    [[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                )
                current_vertices = model_vertices @ rot_z.T + np.array([dyn_x, dyn_y, 0.0], dtype=np.float32)

            corners, ids, _ = detector.detectMarkers(frame)
            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                obj_points, img_points = board.matchImagePoints(corners, ids)

                if obj_points is not None and len(obj_points) >= 4:
                    ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, mtx, dist)
                    if ok:
                        frame = draw_3d_model(frame, current_vertices, model_faces, rvec, tvec, mtx, dist)
                        cv2.drawFrameAxes(frame, mtx, dist, rvec, tvec, 0.05)

            cv2.imshow("ArUco 3D AR", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
