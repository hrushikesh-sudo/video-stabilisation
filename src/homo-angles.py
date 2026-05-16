import cv2
import numpy as np
import csv

# ── Configuration ──────────────────────────────────────────────────────────────

VIDEO_PATH  = r"D:\BTP\55\video.mp4"  # Path to video file, or 0 for webcam
OUTPUT_CSV  = r"D:\BTP\55\homo.csv"  # Output CSV 

# ── Shared utilities ───────────────────────────────────────────────────────────

def rotation_matrix_to_euler(R):
    """
    Convert 3x3 rotation matrix to Euler angles (radians): roll(X), pitch(Y), yaw(Z).
    Returns values in radians.
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0.0
    
    # Returning raw radians instead of np.degrees()
    return [x, y, z]


def get_camera_matrix(frame):
    """Approximates camera matrix K based on frame dimensions."""
    h, w = frame.shape[:2]
    focal = w  # Simple approximation
    K = np.array([[focal, 0, w / 2],
                  [0, focal, h / 2],
                  [0,     0,     1]], dtype=np.float64)
    return K


# ── Method: Homography ─────────────────────────────────────────────────────────

def run_homography(video_path):
    print("\n── Running: Homography (Output in Radians) ──")
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    ret, prev_frame = cap.read()
    if not ret:
        print("  Error: Cannot read video.")
        return []

    K = get_camera_matrix(prev_frame)
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures=1000)
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    rows = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Feature Detection
        kp1, des1 = orb.detectAndCompute(prev_gray, None)
        kp2, des2 = orb.detectAndCompute(gray, None)

        if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
            prev_gray = gray
            continue

        # Matching
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda m: m.distance)
        top_matches = matches[:100]

        if len(top_matches) < 4:
            prev_gray = gray
            continue

        pts1 = np.float32([kp1[m.queryIdx].pt for m in top_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in top_matches])

        # Compute Homography
        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)

        if H is None:
            prev_gray = gray
            continue

        # Decompose Homography to find Rotation
        num_solutions, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)

        # Select the best solution (heuristic: normal pointing towards camera)
        best_R = None
        for i in range(num_solutions):
            if ns[i][2] > 0:
                best_R = Rs[i]
                break
        
        if best_R is None and num_solutions > 0:
            best_R = Rs[0]

        if best_R is not None:
            ax, ay, az = rotation_matrix_to_euler(best_R)
            # Increased rounding to 6 decimal places for radians
            rows.append([frame_idx, "homography", round(ax, 6), round(ay, 6), round(az, 6)])
            print(f"  Frame {frame_idx:4d} | X: {ax:7.4f} rad  Y: {ay:7.4f} rad  Z: {az:7.4f} rad")

        prev_gray = gray

    cap.release()
    print(f"  Done. {len(rows)} frames processed.")
    return rows


# ── Save results to CSV ────────────────────────────────────────────────────────

def save_all_to_csv(all_rows, output_csv):
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        # Updated header to denote Radians
        writer.writerow(["frame", "method", "x", "y", "z"])
        writer.writerows(all_rows)
    print(f"\n✅ Saved {len(all_rows)} total rows to '{output_csv}'")


# ── Run Script ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    video_src = 0 if VIDEO_PATH == "0" else VIDEO_PATH

    all_rows = run_homography(video_src)

    # Sort by frame number
    all_rows.sort(key=lambda r: r[0])

    save_all_to_csv(all_rows, OUTPUT_CSV)