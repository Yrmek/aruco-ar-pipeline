import argparse
import os
import time

import cv2
import numpy as np

BOARD_SIZE = (9, 6)
SQUARE_SIZE = 25.0
CAPTURE_INTERVAL = 0.3
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def build_object_points(board_size: tuple[int, int], square_size: float) -> np.ndarray:
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    return objp * square_size


def calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist) -> float:
    total_error = 0.0
    for obj, img, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, mtx, dist)
        total_error += cv2.norm(img, projected, cv2.NORM_L2) / len(projected)
    return total_error / len(objpoints)


def collect_and_calibrate(cap: cv2.VideoCapture, max_images: int, calib_file: str):
    objp = build_object_points(BOARD_SIZE, SQUARE_SIZE)
    objpoints = []
    imgpoints = []
    last_capture = 0.0
    frame_shape = None

    print(f"Collecting {max_images} chessboard frames (press 'q' to finish early)...")

    while len(objpoints) < max_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_shape = gray.shape[::-1]
        display = frame.copy()

        found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, cv2.CALIB_CB_ADAPTIVE_THRESH)
        now = time.time()

        if found:
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
            cv2.drawChessboardCorners(display, BOARD_SIZE, corners_refined, found)

            if now - last_capture >= CAPTURE_INTERVAL:
                objpoints.append(objp)
                imgpoints.append(corners_refined)
                last_capture = now
                print(f"Captured {len(objpoints)}/{max_images}")
                cv2.putText(display, "SAVED", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

        cv2.putText(
            display,
            f"Collected: {len(objpoints)}/{max_images}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Calibration Capture", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyWindow("Calibration Capture")

    if len(objpoints) < 10 or frame_shape is None:
        raise RuntimeError(f"Not enough calibration frames collected ({len(objpoints)} < 10)")

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, frame_shape, None, None)
    if not ret:
        raise RuntimeError("cv2.calibrateCamera failed")

    reproj_error = calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist)
    print(f"Calibration complete | mean reprojection error: {reproj_error:.4f} px")
    print(f"Camera matrix:\n{mtx}")
    print(f"Distortion coefficients:\n{dist.ravel()}")

    os.makedirs(os.path.dirname(calib_file) or ".", exist_ok=True)
    np.savez(
        calib_file,
        mtx=mtx,
        dist=dist,
        reprojection_error=reproj_error,
        objpoints=objpoints,
        imgpoints=imgpoints,
    )
    return mtx, dist, reproj_error


def run_live_preview(cap: cv2.VideoCapture, mtx: np.ndarray, dist: np.ndarray, saved_error: float | None):
    objp = build_object_points(BOARD_SIZE, SQUARE_SIZE)
    newcameramtx = None
    prev_time = time.time()
    fps_smoothed = 0.0

    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Undistorted", cv2.WINDOW_NORMAL)
    print("Live undistortion preview running (press 'q' or ESC to exit).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if newcameramtx is None:
            h, w = frame.shape[:2]
            newcameramtx, _ = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))

        undistorted = cv2.undistort(frame, mtx, dist, None, newcameramtx)

        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = 1.0 / dt
            fps_smoothed = fps if fps_smoothed == 0.0 else fps_smoothed * 0.9 + fps * 0.1
        prev_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, BOARD_SIZE, None)
        if found:
            ok, rvec, tvec = cv2.solvePnP(objp, corners, mtx, dist)
            if ok:
                projected, _ = cv2.projectPoints(objp, rvec, tvec, mtx, dist)
                live_error = cv2.norm(corners, projected, cv2.NORM_L2) / len(projected)
                cv2.putText(
                    frame,
                    f"Live reproj error: {live_error:.4f} px",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
            cv2.drawChessboardCorners(frame, BOARD_SIZE, corners, found)

        cv2.putText(frame, f"Original | FPS: {int(fps_smoothed)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(undistorted, f"Undistorted | FPS: {int(fps_smoothed)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if saved_error is not None:
            cv2.putText(
                undistorted,
                f"Calib error: {saved_error:.4f} px",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

        cv2.imshow("Original", frame)
        cv2.imshow("Undistorted", undistorted)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break


def main():
    parser = argparse.ArgumentParser(description="Chessboard camera calibration and live undistortion")
    parser.add_argument("--camera", default="0", help="Camera index or stream URL")
    parser.add_argument("--calib", default="data/calib_data.npz", help="Path to calibration .npz file")
    parser.add_argument("--frames", type=int, default=50, help="Number of frames to capture")
    parser.add_argument("--recalibrate", action="store_true", help="Force recalibration even if file exists")
    args = parser.parse_args()

    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.camera}")

    try:
        if args.recalibrate or not os.path.exists(args.calib):
            mtx, dist, saved_error = collect_and_calibrate(cap, args.frames, args.calib)
        else:
            with np.load(args.calib, allow_pickle=True) as data:
                mtx = data["mtx"]
                dist = data["dist"]
                saved_error = float(data["reprojection_error"]) if "reprojection_error" in data else None
            print(f"Loaded calibration from {args.calib}")
            if saved_error is not None:
                print(f"Saved reprojection error: {saved_error:.4f} px")

        run_live_preview(cap, mtx, dist, saved_error)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
