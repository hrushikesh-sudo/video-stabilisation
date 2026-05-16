import cv2
import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt
from pathlib import Path

# ------------------------------
# Base directory
# ------------------------------
BASE_DIR = r"D:\BTP\data"

# ------------------------------
# Butterworth low-pass settings
# ------------------------------
BUTTER_ORDER = 4
BUTTER_RHO   = 0.2

# ------------------------------
# Process videos 1 to 25
# ------------------------------
for VIDEO_NUMBER in range(1, 26):

    print("\n" + "=" * 60)
    print(f"Processing VIDEO {VIDEO_NUMBER}")
    print("=" * 60)

    video_dir = Path(BASE_DIR) / str(VIDEO_NUMBER)

    video_path  = video_dir / "video.mp4"
    output_path = video_dir / "gyro.csv"

    try:

        # ------------------------------
        # Automatically find gyro file
        # ------------------------------
        gyro_candidates = list(video_dir.glob("gyro_log*"))

        if len(gyro_candidates) == 0:
            raise FileNotFoundError(
                f"No file starting with 'gyro_log' in {video_dir}"
            )

        gyro_txt = gyro_candidates[0]

        print(f"Using gyro file: {gyro_txt.name}")

        # ------------------------------
        # Automatically find frame timestamp file
        # ------------------------------
        frame_candidates = list(
            video_dir.glob("frame_timestamps*")
        )

        if len(frame_candidates) == 0:
            frame_times_txt = None
            print("No frame_timestamps file found.")
        else:
            frame_times_txt = frame_candidates[0]
            print(
                f"Using frame timestamp file: "
                f"{frame_times_txt.name}"
            )

        # ------------------------------
        # Load gyro TXT file
        # ------------------------------
        gyro_df = pd.read_csv(
            gyro_txt,
            sep=r"\s+",
            header=None,
            names=[
                'timestamp_ns',
                'x',
                'y',
                'z',
                'system_timestamp',
                'accuracy'
            ],
            engine='python'
        )

        # Convert nanoseconds -> seconds
        sensor_times = (
            gyro_df['timestamp_ns'].to_numpy()
            - gyro_df['timestamp_ns'].iloc[0]
        ) / 1e6

        gyro_data = gyro_df[['x', 'y', 'z']].to_numpy()

        print(f"Loaded {len(gyro_df)} gyro samples")

        # ------------------------------
        # Butterworth low-pass filtering
        # ------------------------------
        dt = np.median(np.diff(sensor_times))
        fs = 1.0 / dt
        fc = BUTTER_RHO * (fs / 2.0)

        b, a = butter(
            BUTTER_ORDER,
            fc,
            btype='low',
            fs=fs
        )

        gyro_filt = np.column_stack([
            filtfilt(b, a, gyro_data[:, axis])
            for axis in range(3)
        ])

        print(f"Gyro sampling rate: {fs:.2f} Hz")
        print(f"Low-pass cutoff: {fc:.2f} Hz")

        # ------------------------------
        # Load frame timestamps
        # ------------------------------
        try:

            if frame_times_txt is None:
                raise FileNotFoundError

            frame_df = pd.read_csv(
                frame_times_txt,
                sep=r"\s+",
                header=None,
                names=[
                    'timestamp_ns',
                    'col2',
                    'col3',
                    'col4',
                    'system_timestamp',
                    'exposure',
                    'frame_id'
                ],
                engine='python'
            )

            video_timestamps = (
                frame_df['timestamp_ns'].to_numpy()
                - frame_df['timestamp_ns'].iloc[0]
            ) / 1e6

            print(
                f"Loaded {len(video_timestamps)} "
                f"frame timestamps"
            )

        except FileNotFoundError:

            print("Frame timestamp file not found.")
            print("Falling back to FPS timestamps.")

            cap = cv2.VideoCapture(str(video_path))

            fps = cap.get(cv2.CAP_PROP_FPS)
            n_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            cap.release()

            video_timestamps = np.arange(n_frames) / fps

            print(f"FPS = {fps:.3f}")
            print(f"Frames = {n_frames}")

        if len(video_timestamps) < 2:
            raise ValueError(
                "Need at least 2 frame timestamps"
            )

        # ------------------------------
        # Integrate gyro between frames
        # ------------------------------
        rotation_deltas = np.zeros(
            (len(video_timestamps) - 1, 3)
        )

        for i in range(len(video_timestamps) - 1):

            t_start = video_timestamps[i]
            t_end   = video_timestamps[i + 1]

            # gyro samples inside interval
            mask = (
                (sensor_times > t_start)
                & (sensor_times < t_end)
            )

            interval_times = np.concatenate([
                [t_start],
                sensor_times[mask],
                [t_end]
            ])

            # interpolate gyro values
            interval_gyro = np.column_stack([
                np.interp(
                    interval_times,
                    sensor_times,
                    gyro_filt[:, axis]
                )
                for axis in range(3)
            ])

            # integrate angular velocity
            rotation_deltas[i] = np.trapezoid(
                interval_gyro,
                x=interval_times,
                axis=0
            )

        # ------------------------------
        # Save output CSV
        # ------------------------------
        out = pd.DataFrame({
            'timestamp_sec': video_timestamps[1:],
            'x': rotation_deltas[:, 0],
            'y': rotation_deltas[:, 1],
            'z': rotation_deltas[:, 2],
        })

        out.to_csv(output_path, index=False)

        print("\nSaved per-frame gyro rotations to:")
        print(output_path)
        print(
            f"Total frames processed: "
            f"{len(rotation_deltas)}"
        )

    except Exception as e:

        print(f"\nError processing VIDEO {VIDEO_NUMBER}")
        print(e)
        continue

print("\nAll processing complete.")