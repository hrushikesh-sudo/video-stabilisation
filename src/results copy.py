"""
===========================================================
BATCH VIDEO STABILIZATION METRICS
===========================================================

This script:

1. Recursively searches for ALL .mp4 videos inside:
   D:\BTP\data

2. Computes metrics for every video found

3. Saves everything into a CSV file

-----------------------------------------------------------
METRICS
-----------------------------------------------------------

1. Cropping Ratio (C)
2. Distortion Value (D)
3. Stability Score (S)
4. Accumulated Optical Flow (A)

-----------------------------------------------------------
OUTPUT CSV
-----------------------------------------------------------

video_metrics.csv

Columns:
Folder, Video, CroppingRatio, DistortionValue,
StabilityScore, AccumulatedOpticalFlow

===========================================================
"""

import os
from glob import glob

import cv2
import numpy as np
import pandas as pd
from scipy.signal import welch

# ============================================================
# ROOT DIRECTORY
# ============================================================

ROOT_DIR = r"D:\BTP\sota"

# ============================================================
# PARAMETERS
# ============================================================

MAX_CORNERS = 300
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 8

# ============================================================
# HELPERS
# ============================================================

def get_features(gray):

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE
    )

    return pts


def valid_homography(H):

    if H is None:
        return False

    if np.isnan(H).any():
        return False

    return True


def low_frequency_energy(ps):

    total = np.sum(ps)

    if total < 1e-8:
        return 0

    low = np.sum(ps[:5])

    return low / total

# ============================================================
# METRIC FUNCTION
# ============================================================

def compute_metrics(video_path):

    cap = cv2.VideoCapture(video_path)

    ret, prev = cap.read()

    if not ret:
        print(f"Could not read: {video_path}")
        return None

    h, w = prev.shape[:2]

    prev_gray = cv2.cvtColor(
        prev,
        cv2.COLOR_BGR2GRAY
    )

    # ========================================================
    # STORAGE
    # ========================================================

    all_dx = []
    all_dy = []
    all_da = []

    cropping_ratios = []
    distortions = []

    accumulated_flow = 0.0

    frame_idx = 0

    # ========================================================
    # PROCESS VIDEO
    # ========================================================

    while True:

        ret, curr = cap.read()

        if not ret:
            break

        curr_gray = cv2.cvtColor(
            curr,
            cv2.COLOR_BGR2GRAY
        )

        # ====================================================
        # FEATURE TRACKING
        # ====================================================

        prev_pts = get_features(prev_gray)

        if prev_pts is None:
            prev_gray = curr_gray.copy()
            continue

        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            prev_pts,
            None
        )

        if curr_pts is None:
            prev_gray = curr_gray.copy()
            continue

        idx = status.flatten() == 1

        prev_pts_valid = prev_pts[idx]
        curr_pts_valid = curr_pts[idx]

        if len(prev_pts_valid) < 10:
            prev_gray = curr_gray.copy()
            continue

        # ====================================================
        # HOMOGRAPHY
        # ====================================================

        H, mask = cv2.findHomography(
            prev_pts_valid,
            curr_pts_valid,
            cv2.RANSAC
        )

        if not valid_homography(H):
            prev_gray = curr_gray.copy()
            continue

        # ====================================================
        # MOTION PARAMETERS
        # ====================================================

        dx = H[0, 2]
        dy = H[1, 2]

        da = np.arctan2(
            H[1, 0],
            H[0, 0]
        )

        all_dx.append(dx)
        all_dy.append(dy)
        all_da.append(da)

        # ====================================================
        # ACCUMULATED OPTICAL FLOW
        # ====================================================

        flow_vectors = (
            curr_pts_valid - prev_pts_valid
        )

        flow_mag = np.linalg.norm(
            flow_vectors,
            axis=2
        )

        mean_flow = np.mean(flow_mag)

        accumulated_flow += mean_flow

        # ====================================================
        # CROPPING RATIO
        # ====================================================

        corners = np.array([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ], dtype=np.float32).reshape(-1, 1, 2)

        transformed = cv2.perspectiveTransform(
            corners,
            H
        )

        xs = transformed[:, 0, 0]
        ys = transformed[:, 0, 1]

        min_x = np.max([0, np.min(xs)])
        max_x = np.min([w, np.max(xs)])

        min_y = np.max([0, np.min(ys)])
        max_y = np.min([h, np.max(ys)])

        valid_w = max(0, max_x - min_x)
        valid_h = max(0, max_y - min_y)

        crop_ratio = (
            valid_w * valid_h
        ) / (w * h)

        cropping_ratios.append(crop_ratio)

        # ====================================================
        # DISTORTION VALUE
        # ====================================================

        H_affine = H[:2, :2]

        sx = np.linalg.norm(
            H_affine[:, 0]
        )

        sy = np.linalg.norm(
            H_affine[:, 1]
        )

        distortion = abs(sx - sy)

        distortions.append(distortion)

        prev_gray = curr_gray.copy()

        frame_idx += 1

    cap.release()

    # ========================================================
    # HANDLE EMPTY
    # ========================================================

    if len(all_dx) == 0:
        return None

    # ========================================================
    # STABILITY SCORE
    # ========================================================

    dx = np.array(all_dx)
    dy = np.array(all_dy)
    da = np.array(all_da)

    fx, ps_dx = welch(dx)
    fy, ps_dy = welch(dy)
    fa, ps_da = welch(da)

    stability_score = (
        low_frequency_energy(ps_dx)
        + low_frequency_energy(ps_dy)
        + low_frequency_energy(ps_da)
    ) / 3.0

    # ========================================================
    # FINAL METRICS
    # ========================================================

    C = np.mean(cropping_ratios)
    D = np.mean(distortions)
    S = stability_score
    A = accumulated_flow / max(1, frame_idx)

    return C, D, S, A

# ============================================================
# FIND ALL VIDEOS RECURSIVELY
# ============================================================

video_files = glob(
    os.path.join(ROOT_DIR, "**", "*.mp4"),
    recursive=True
)

print(f"\nFound {len(video_files)} videos.")

# ============================================================
# MAIN LOOP
# ============================================================

results = []

for video_path in video_files:

    video_name = os.path.basename(video_path)

    folder_name = os.path.basename(
        os.path.dirname(video_path)
    )

    print("\n===================================================")
    print(f"Folder : {folder_name}")
    print(f"Video  : {video_name}")
    print("===================================================")

    metrics = compute_metrics(video_path)

    if metrics is None:
        print("Failed.")
        continue

    C, D, S, A = metrics

    print(f"Cropping Ratio          : {C:.6f}")
    print(f"Distortion Value        : {D:.6f}")
    print(f"Stability Score         : {S:.6f}")
    print(f"Accumulated OpticalFlow : {A:.6f}")

    results.append({
        "Folder": folder_name,
        "Video": video_name,
        "CroppingRatio": C,
        "DistortionValue": D,
        "StabilityScore": S,
        "AccumulatedOpticalFlow": A
    })

# ============================================================
# SAVE CSV
# ============================================================

df = pd.DataFrame(results)

output_csv = os.path.join(
    ROOT_DIR,
    "video_metrics.csv"
)

df.to_csv(
    output_csv,
    index=False
)

print("\n===================================================")
print("DONE")
print("===================================================")
print(f"CSV Saved At:\n{output_csv}")
print("===================================================")