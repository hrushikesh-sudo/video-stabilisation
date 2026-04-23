import cv2

cap1 = cv2.VideoCapture(r"D:\BTP\src\stabilized.mp4")
cap2 = cv2.VideoCapture(r"D:\BTP\4\video.mp4")

while True:
    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if not ret1 or not ret2:
        break

    # Resize to same height
    h = 480
    frame1 = cv2.resize(frame1, (int(frame1.shape[1]*h/frame1.shape[0]), h))
    frame2 = cv2.resize(frame2, (int(frame2.shape[1]*h/frame2.shape[0]), h))

    # Combine horizontally
    combined = cv2.hconcat([frame1, frame2])

    cv2.imshow("Comparison", combined)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap1.release()
cap2.release()
cv2.destroyAllWindows()