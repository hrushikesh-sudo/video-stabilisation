import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import medfilt

# ==========================================================
# HYPERPARAMETERS
# ==========================================================

VIDEO_NUMBER = 55
GYRO_FILE = rf"D:\BTP\{VIDEO_NUMBER}\Gyroscope.csv"
FRAME_TIME_FILE = rf"D:\BTP\{VIDEO_NUMBER}\frame_timestamps.csv"
HOMOGRAPHY_FILE = rf"D:\BTP\{VIDEO_NUMBER}\homo.csv"
OUTPUT_ROTATION_FILE = rf"D:\BTP\{VIDEO_NUMBER}\output.csv"

TIME_OFFSET_X = 0.3
TIME_OFFSET_Y = 0.3
TIME_OFFSET_Z = 0.3

MAX_FRAMES = 10000

MEDIAN_KERNEL = 3
LPF_WINDOW = 9   # <<< LOW PASS strength (increase = smoother)

GRID_ALPHA = 0.6
GRID_STYLE = "--"

# ==========================================================
# SIMPLE LOW PASS FILTER (MOVING AVERAGE)
# ==========================================================

def low_pass_filter(signal, window):
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')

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
# INTERPOLATE GYRO WITH OFFSETS
# ==========================================================

frame_times_x = frame_times + TIME_OFFSET_X
frame_times_y = frame_times + TIME_OFFSET_Y
frame_times_z = frame_times + TIME_OFFSET_Z

wx_frame = np.interp(frame_times_x, gyro_time, wx)
wy_frame = np.interp(frame_times_y, gyro_time, wy)
wz_frame = np.interp(frame_times_z, gyro_time, wz)

# ==========================================================
# INTEGRATION (TRAPEZOIDAL)
# ==========================================================

dt_x = np.diff(frame_times_x)
dt_y = np.diff(frame_times_y)
dt_z = np.diff(frame_times_z)

dx = 0.5 * (wx_frame[:-1] + wx_frame[1:]) * dt_x
dy = 0.5 * (wy_frame[:-1] + wy_frame[1:]) * dt_y
dz = 0.5 * (wz_frame[:-1] + wz_frame[1:]) * dt_z

dx = -dx  # sign fix

# ==========================================================
# LOAD HOMOGRAPHY DATA
# ==========================================================

ref_df = pd.read_csv(HOMOGRAPHY_FILE)

ref_dx = ref_df["x"].values
ref_dy = ref_df["y"].values
ref_dz = ref_df["z"].values

# ==========================================================
# SMOOTH HOMOGRAPHY (MEDIAN + LOW PASS)
# ==========================================================

# remove spikes
ref_dx = medfilt(ref_dx, MEDIAN_KERNEL)
ref_dy = medfilt(ref_dy, MEDIAN_KERNEL)
ref_dz = medfilt(ref_dz, MEDIAN_KERNEL)

# low-pass smoothing
ref_dx = low_pass_filter(ref_dx, LPF_WINDOW)
ref_dy = low_pass_filter(ref_dy, LPF_WINDOW)
ref_dz = low_pass_filter(ref_dz, LPF_WINDOW)

# ==========================================================
# LIMIT SIZE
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
# SAVE ROTATIONS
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

# ==========================================================
# CORRELATION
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

# X
axes[0].plot(frames, dx, label="Gyro X")
axes[0].plot(frames, ref_dx, label="Homo X (Smoothed)")
axes[0].set_title("Angular X")
axes[0].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[0].legend()

# Y
axes[1].plot(frames, dy, label="Gyro Y")
axes[1].plot(frames, ref_dy, label="Homo Y (Smoothed)")
axes[1].set_title("Angular Y")
axes[1].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[1].legend()

# Z
axes[2].plot(frames, dz, label="Gyro Z")
axes[2].plot(frames, ref_dz, label="Homo Z (Smoothed)")
axes[2].set_title("Angular Z")
axes[2].grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)
axes[2].legend()

plt.tight_layout()
plt.show()