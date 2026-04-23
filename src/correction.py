import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, medfilt

# ==========================================================
# HYPERPARAMETERS
# ==========================================================

VIDEO_NUMBER = 4
GYRO_FILE = r"D:\BTP\4\Gyroscope.csv"
FRAME_TIME_FILE = r"D:\BTP\4\frame_timestamps.csv"
HOMOGRAPHY_FILE = r"D:\BTP\4\homo-4.csv"
OUTPUT_ROTATION_FILE = rf"D:\BTP\{VIDEO_NUMBER}\output.csv"

# Keep offsets (as you said)
TIME_OFFSET_X = 0.37
TIME_OFFSET_Y = 0.36
TIME_OFFSET_Z = 0.36

MAX_FRAMES = 10000

SG_WINDOW = 15
SG_POLY = 5

MEDIAN_KERNEL = 3

GRID_ALPHA = 0.6
GRID_STYLE = "--"

# ==========================================================
# LOAD GYRO DATA
# ==========================================================

gyro_df = pd.read_csv(GYRO_FILE)

gyro_time = gyro_df["seconds_elapsed"].values
wx = gyro_df["x"].values
wy = gyro_df["y"].values
wz = gyro_df["z"].values

# ==========================================================
# LOAD FRAME TIMES
# ==========================================================

frame_times = pd.read_csv(
    FRAME_TIME_FILE,
    header=None,
    encoding="utf-16"
)[0].values.astype(float)

# ==========================================================
# ESTIMATE GYRO RATE
# ==========================================================

gyro_rate = 1 / np.mean(np.diff(gyro_time))
print("Estimated gyro rate:", gyro_rate)

# ==========================================================
# FILTERING (ONLY ONE — Savitzky-Golay)
# ==========================================================

wx = savgol_filter(wx, SG_WINDOW, SG_POLY)
wy = savgol_filter(wy, SG_WINDOW, SG_POLY)
wz = savgol_filter(wz, SG_WINDOW, SG_POLY)

# ==========================================================
# INTERPOLATE GYRO WITH OFFSETS
# ==========================================================

frame_times_x = frame_times + TIME_OFFSET_X
frame_times_y = frame_times + TIME_OFFSET_Y
frame_times_z = frame_times + TIME_OFFSET_Z

wx_frame = np.interp(frame_times_x, gyro_time, wx)
wy_frame = np.interp(frame_times_y, gyro_time, wy)
wz_frame = np.interp(frame_times_z, gyro_time, wz)

# ==========================================================
# TRAPEZOIDAL INTEGRATION
# ==========================================================

dt_x = np.diff(frame_times_x)
dt_y = np.diff(frame_times_y)
dt_z = np.diff(frame_times_z)

dx = 0.5 * (wx_frame[:-1] + wx_frame[1:]) * dt_x
dy = 0.5 * (wy_frame[:-1] + wy_frame[1:]) * dt_y
dz = 0.5 * (wz_frame[:-1] + wz_frame[1:]) * dt_z

# Keep your sign correction
dx = -dx

# ==========================================================
# LOAD HOMOGRAPHY DATA
# ==========================================================

ref_df = pd.read_csv(HOMOGRAPHY_FILE)

ref_dx = medfilt(ref_df["x"].values, MEDIAN_KERNEL)
ref_dy = medfilt(ref_df["y"].values, MEDIAN_KERNEL)
ref_dz = medfilt(ref_df["z"].values, MEDIAN_KERNEL)

# ==========================================================
# LIMIT FRAME COUNT
# ==========================================================

N = min(MAX_FRAMES, len(dx), len(ref_dx))

dx = dx[:N]
dy = dy[:N]
dz = dz[:N]

ref_dx = ref_dx[:N]
ref_dy = ref_dy[:N]
ref_dz = ref_dz[:N]

frames = np.arange(N)

# ==========================================================
# SANITY CHECK (IMPORTANT)
# ==========================================================

print("Max rotation per frame (rad):")
print("X:", np.max(np.abs(dx)))
print("Y:", np.max(np.abs(dy)))
print("Z:", np.max(np.abs(dz)))

print("Mean rotation:")
print("X:", np.mean(dx))
print("Y:", np.mean(dy))
print("Z:", np.mean(dz))

# ==========================================================
# SAVE ROTATIONS BETWEEN FRAMES
# ==========================================================

rotation_df = pd.DataFrame({
    "frame_start": frames,
    "frame_end": frames + 1,
    "start_time_sec": frame_times[:N],
    "end_time_sec": frame_times[1:N + 1],
    "x": dx,
    "y": dy,
    "z": dz,
})

rotation_df.to_csv(OUTPUT_ROTATION_FILE, index=False)
print(f"Saved frame-to-frame rotations to {OUTPUT_ROTATION_FILE}")

# ==========================================================
# CORRELATIONS
# ==========================================================

corr_x = np.corrcoef(dx, ref_dx)[0, 1]
corr_y = np.corrcoef(dy, ref_dy)[0, 1]
corr_z = np.corrcoef(dz, ref_dz)[0, 1]

print(f"Correlation X: {corr_x:.3f}")
print(f"Correlation Y: {corr_y:.3f}")
print(f"Correlation Z: {corr_z:.3f}")

# ==========================================================
# PLOTTING
# ==========================================================

fig, axes = plt.subplots(3, 1, figsize=(10, 10))

fig.suptitle(f"Video {VIDEO_NUMBER}", fontsize=16)

# -------- X --------
axes[0].plot(frames, dx, label="Gyro X")
axes[0].plot(frames, ref_dx, label="Homography X")

axes[0].set_title("Angular Displacement X")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[0].legend()

axes[0].text(
    0.02, 0.9,
    f"Correlation: {corr_x:.3f}",
    transform=axes[0].transAxes,
    bbox=dict(facecolor="white", alpha=0.85)
)

# -------- Y --------
axes[1].plot(frames, dy, label="Gyro Y")
axes[1].plot(frames, ref_dy, label="Homography Y")

axes[1].set_title("Angular Displacement Y")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[1].legend()

axes[1].text(
    0.02, 0.9,
    f"Correlation: {corr_y:.3f}",
    transform=axes[1].transAxes,
    bbox=dict(facecolor="white", alpha=0.85)
)

# -------- Z --------
axes[2].plot(frames, dz, label="Gyro Z")
axes[2].plot(frames, ref_dz, label="Homography Z")

axes[2].set_title("Angular Displacement Z")
axes[2].set_ylabel("Amplitude")
axes[2].set_xlabel("Frame")
axes[2].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[2].legend()

axes[2].text(
    0.02, 0.9,
    f"Correlation: {corr_z:.3f}",
    transform=axes[2].transAxes,
    bbox=dict(facecolor="white", alpha=0.85)
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()