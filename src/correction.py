import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, savgol_filter, medfilt

# ==========================================================
# HYPERPARAMETERS
# ==========================================================

VIDEO_NUMBER = 2
GYRO_FILE = r"D:\BTP\2\Gyroscope.csv"
FRAME_TIME_FILE = r"D:\BTP\2\frame_timestamps.csv"
HOMOGRAPHY_FILE = r"D:\BTP\src\homo-2.csv"

# Separate time offsets for each axis
TIME_OFFSET_X = 0.30
TIME_OFFSET_Y = 0.30
TIME_OFFSET_Z = 0.30

MAX_FRAMES = 100

SG_WINDOW = 15
SG_POLY = 5

LOWPASS_CUTOFF = 8
LOWPASS_ORDER = 2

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
# FILTERING
# ==========================================================

wx = savgol_filter(wx, SG_WINDOW, SG_POLY)
wy = savgol_filter(wy, SG_WINDOW, SG_POLY)
wz = savgol_filter(wz, SG_WINDOW, SG_POLY)

def lowpass_filter(data, cutoff, fs, order):
    nyq = 0.5 * fs
    norm_cutoff = cutoff / nyq
    b, a = butter(order, norm_cutoff, btype="low")
    return filtfilt(b, a, data)

wx = lowpass_filter(wx, LOWPASS_CUTOFF, gyro_rate, LOWPASS_ORDER)
wy = lowpass_filter(wy, LOWPASS_CUTOFF, gyro_rate, LOWPASS_ORDER)
wz = lowpass_filter(wz, LOWPASS_CUTOFF, gyro_rate, LOWPASS_ORDER)

# ==========================================================
# INTERPOLATE GYRO WITH DIFFERENT OFFSETS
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

# Sign correction if needed
dx = -dx

frames = np.arange(N)

# ==========================================================
# NORMALIZATION
# ==========================================================

def normalize(sig):
    r = np.max(np.abs(sig))
    if r < 1e-10:
        return sig
    return sig / r

dx_n = normalize(dx)
dy_n = normalize(dy)
dz_n = normalize(dz)

ref_dx_n = normalize(ref_dx)
ref_dy_n = normalize(ref_dy)
ref_dz_n = normalize(ref_dz)

# ==========================================================
# CORRELATIONS
# ==========================================================

corr_x = np.corrcoef(dx_n, ref_dx_n)[0,1]
corr_y = np.corrcoef(dy_n, ref_dy_n)[0,1]
corr_z = np.corrcoef(dz_n, ref_dz_n)[0,1]

print(f"Correlation X: {corr_x:.3f}")
print(f"Correlation Y: {corr_y:.3f}")
print(f"Correlation Z: {corr_z:.3f}")



# ==========================================================
# PLOTTING
# ==========================================================


fig, axes = plt.subplots(3, 1, figsize=(10, 10))

# -------- Entire Figure Title --------
fig.suptitle(
    f"Video {VIDEO_NUMBER}",
    fontsize=16,
)

# -------- X --------
axes[0].plot(frames, dx_n, label="Gyro X (normalized)")
axes[0].plot(frames, ref_dx_n, label="Homography X (normalized)")

axes[0].set_title("Angular Displacement X — Shape Comparison")
axes[0].set_ylabel("Normalized Amplitude")

axes[0].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[0].legend()

axes[0].text(
    0.02, 0.9,
    f"Correlation: {corr_x:.3f}",
    transform=axes[0].transAxes,
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.85)
)

# -------- Y --------
axes[1].plot(frames, dy_n, label="Gyro Y (normalized)")
axes[1].plot(frames, ref_dy_n, label="Homography Y (normalized)")

axes[1].set_title("Angular Displacement Y — Shape Comparison")
axes[1].set_ylabel("Normalized Amplitude")

axes[1].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[1].legend()

axes[1].text(
    0.02, 0.9,
    f"Correlation: {corr_y:.3f}",
    transform=axes[1].transAxes,
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.85)
)

# -------- Z --------
axes[2].plot(frames, dz_n, label="Gyro Z (normalized)")
axes[2].plot(frames, ref_dz_n, label="Homography Z (normalized)")

axes[2].set_title("Angular Displacement Z — Shape Comparison")
axes[2].set_ylabel("Normalized Amplitude")
axes[2].set_xlabel("Frame")

axes[2].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[2].legend()

axes[2].text(
    0.02, 0.9,
    f"Correlation: {corr_z:.3f}",
    transform=axes[2].transAxes,
    fontsize=11,
    bbox=dict(facecolor="white", alpha=0.85)
)

# -------- Layout Adjustment --------
plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.show()