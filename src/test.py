import cv2
import numpy as np

input_path = r"D:\BTP\4\video.mp4"
output_path = r"D:\BTP\4\output_1600x1200.mp4"

target_w, target_h = 1600, 1200

cap = cv2.VideoCapture(input_path)
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (target_w, target_h))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h))

    # Create black canvas
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    # Center the image
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    out.write(canvas)

cap.release()
out.release()

print("✅ Video resized (with aspect ratio preserved)")