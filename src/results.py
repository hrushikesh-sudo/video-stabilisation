import cv2
import numpy as np
from scipy.signal import welch
import os
from glob import glob

# ============================================================
# ROOT DIRECTORY
# ============================================================

ROOT_DIR = r"D:\BTP\sota"

# ============================================================
# CONFIG
# ============================================================

MAX_CORNERS = 300
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 10

OUTPUT_TXT = os.path.join(ROOT_DIR, "video_metrics-sota.txt")

# ============================================================
# EXTRACT ROTATION ANGLES
# ============================================================

def extract_rotation_angles(video_path):

    cap = cv2.VideoCapture(video_path)

    ret, prev = cap.read()

    if not ret:
        raise Exception(f"Could not read video: {video_path}")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    angles = []

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect feature points
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=MAX_CORNERS,
            qualityLevel=QUALITY_LEVEL,
            minDistance=MIN_DISTANCE
        )

        if prev_pts is None:
            prev_gray = gray
            continue

        # Track features
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            gray,
            prev_pts,
            None
        )

        if curr_pts is None:
            prev_gray = gray
            continue

        status = status.flatten()

        valid_prev = prev_pts[status == 1]
        valid_curr = curr_pts[status == 1]

        if len(valid_prev) < 10:
            prev_gray = gray
            continue

        # Estimate affine transform
        M, _ = cv2.estimateAffinePartial2D(
            valid_prev,
            valid_curr
        )

        if M is not None:

            angle = np.arctan2(M[1, 0], M[0, 0])

            angle_deg = np.degrees(angle)

            angles.append(angle_deg)

        prev_gray = gray

    cap.release()

    return np.array(angles)

# ============================================================
# COMPUTE METRICS
# ============================================================

def compute_metrics(angles):

    # RMS Angular Velocity
    angular_velocity = np.diff(angles)

    rms_velocity = np.sqrt(
        np.mean(angular_velocity ** 2)
    )

    # Smoothness
    second_derivative = np.diff(angles, n=2)

    smoothness = np.mean(
        second_derivative ** 2
    )

    # Stability Score
    freqs, power = welch(angles)

    split = int(0.2 * len(power))

    low_freq_energy = np.sum(power[:split])

    total_energy = np.sum(power)

    stability_score = low_freq_energy / total_energy

    return stability_score, smoothness, rms_velocity

# ============================================================
# FIND ALL VIDEOS
# ============================================================

all_results = []

for i in range(1, 16):

    folder_path = os.path.join(ROOT_DIR, str(i))

    if not os.path.exists(folder_path):
        print(f"Folder missing: {folder_path}")
        continue

    print(f"\n============================")
    print(f"Processing Folder {i}")
    print(f"============================")

    # --------------------------------------------------------
    # Find all mp4 videos using glob
    # --------------------------------------------------------

    video_files = glob(
        os.path.join(folder_path, "*.mp4")
    )

    if len(video_files) == 0:
        print("No mp4 files found.")
        continue

    # --------------------------------------------------------
    # Process each video
    # --------------------------------------------------------

    for video_path in video_files:

        video_file = os.path.basename(video_path)

        print(f"\nProcessing: {video_file}")

        try:

            angles = extract_rotation_angles(video_path)

            if len(angles) < 5:
                print("Not enough motion data.")
                continue

            stability, smoothness, rms_velocity = compute_metrics(angles)

            result = {
                "folder": i,
                "video": video_file,
                "stability": stability,
                "smoothness": smoothness,
                "rms_velocity": rms_velocity
            }

            all_results.append(result)

            print(f"Stability Score      : {stability:.6f}")
            print(f"Smoothness Score     : {smoothness:.6f}")
            print(f"RMS Angular Velocity : {rms_velocity:.6f}")

        except Exception as e:

            print(f"Error processing {video_file}")
            print(str(e))

# ============================================================
# SAVE RESULTS
# ============================================================

with open(OUTPUT_TXT, "w") as f:

    f.write("VIDEO STABILIZATION METRICS\n")
    f.write("=" * 60 + "\n\n")

    for r in all_results:

        f.write(f"Folder                : {r['folder']}\n")
        f.write(f"Video                 : {r['video']}\n")
        f.write(f"Stability Score       : {r['stability']:.6f}\n")
        f.write(f"Smoothness Score      : {r['smoothness']:.6f}\n")
        f.write(f"RMS Angular Velocity  : {r['rms_velocity']:.6f}\n")
        f.write("-" * 60 + "\n")

print("\n====================================")
print("ALL RESULTS SAVED")
print(f"Saved to: {OUTPUT_TXT}")
print("====================================")