import cv2
import pandas as pd
import numpy as np

c1 = r'D:\BTP\4\Gyroscope.csv'
c2 = r'D:\BTP\4\Camera\video.mp4'
output_path = 'gyro-4.csv'

df = pd.read_csv(c1)

sensor_times = df['seconds_elapsed'].to_numpy()
gyro_data = df[['x', 'y', 'z']].to_numpy()

video = cv2.VideoCapture(c2)
video_timestamps = []

while True:
    ret, frame = video.read()
    if not ret:
        break
    video_timestamps.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)

video.release()
video_timestamps = np.array(video_timestamps)

rotation_deltas = []

for i in range(len(video_timestamps) - 1):
    t_start = video_timestamps[i]
    t_end = video_timestamps[i + 1]

    mask = (sensor_times > t_start) & (sensor_times < t_end)

    interval_times = np.concatenate([
        [t_start],
        sensor_times[mask],
        [t_end]
    ])

    interval_gyro = np.column_stack([
        np.interp(interval_times, sensor_times, gyro_data[:, axis])
        for axis in range(3)
    ])

    delta = np.trapezoid(interval_gyro, x=interval_times, axis=0)
    rotation_deltas.append(delta)

rotation_deltas = np.array(rotation_deltas)

df_deltas = pd.DataFrame(rotation_deltas, columns=['x', 'y', 'z'])
df_deltas.insert(0, 'timestamp_sec', video_timestamps[1:])

df_deltas.to_csv(output_path, index=False)

print(f"Integration complete. Saved to {output_path}")
