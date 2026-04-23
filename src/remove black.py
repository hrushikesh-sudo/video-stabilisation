import cv2
import numpy as np

cap = cv2.VideoCapture(r"D:\BTP\src\stabilized.mp4")

fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter("inpainted.mp4",
                      cv2.VideoWriter_fourcc(*'mp4v'),
                      fps, (w, h))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Create mask for black pixels
    # (tune threshold if needed)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray < 10).astype(np.uint8) * 255

    # Clean mask (remove noise)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # Inpaint
    inpainted = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)

    out.write(inpainted)

cap.release()
out.release()