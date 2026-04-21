import cv2
import pandas as pd
import numpy as np
from scipy.integrate import simpson # More accurate than trapezoidal

c1 = r'D:\BTP\4\Gyroscope.csv'
c2 = r'D:\BTP\4\Camera\video.mp4'
output_path = 'gyro-4.csv'
df = pd.read_csv(c1)
sensor_times = df['seconds_elapsed'].values
# Gyro data is usually angular velocity (rad/s)
gyro_data = df[['x', 'y', 'z']].values 

# 2. Get video timestamps
video = cv2.VideoCapture(c2)
video_timestamps = []
while True:
    ret, frame = video.read()
    if not ret: break
    video_timestamps.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
video.release()

# 3. Integrate Gyro samples between Frame Timestamps
# We calculate the area under the curve between t_start and t_end
rotation_deltas = []

for i in range(len(video_timestamps) - 1):
    t_start = video_timestamps[i]
    t_end = video_timestamps[i+1]
    
    # Filter gyro samples that fell within this frame's duration
    mask = (sensor_times >= t_start) & (sensor_times <= t_end)
    interval_times = sensor_times[mask]
    interval_gyro = gyro_data[mask]
    
    if len(interval_times) > 1:
        # Integrate each axis (x, y, z) using the trapezoidal rule
        # Delta Angle = Integral of Angular Velocity dt
        delta_x = np.trapz(interval_gyro[:, 0], x=interval_times)
        delta_y = np.trapz(interval_gyro[:, 1], x=interval_times)
        delta_z = np.trapz(interval_gyro[:, 2], x=interval_times)
        rotation_deltas.append([delta_x, delta_y, delta_z])
    else:
        # Fallback if no sensor data was captured between these two frames
        rotation_deltas.append([0.0, 0.0, 0.0])

rotation_deltas = np.array(rotation_deltas)

# 4. Save to CSV
df_deltas = pd.DataFrame(rotation_deltas, columns=['x', 'y', 'z'])
df_deltas.insert(0, 'timestamp_sec', video_timestamps[1:])

df_deltas.to_csv(output_path, index=False)

print(f"Integration complete. Saved to {output_path}")