import cv2, numpy as np, os

# ------------------------------
ARUCO_DICT = cv2.aruco.DICT_6X6_250

SQUARES_HORIZONTALLY = 7
SQUARES_VERTICALLY = 5

SQUARE_LENGTH = 0.03
MARKER_LENGTH = 0.015

PATH = r'D:\BTP\calibration\images'
# ------------------------------

def calibrate():

    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    board = cv2.aruco.CharucoBoard(
        (SQUARES_HORIZONTALLY, SQUARES_VERTICALLY),
        SQUARE_LENGTH, MARKER_LENGTH, dictionary
    )

    detector = cv2.aruco.CharucoDetector(board)

    files = sorted([os.path.join(PATH, f) for f in os.listdir(PATH) if f.lower().endswith(".jpeg")])
    if not files:
        print("❌ No images found"); return

    objpoints = []  # 3D points
    imgpoints = []  # 2D points
    size = None

    for f in files:
        img = cv2.imread(f)
        if img is None: continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        if size is not None:
            print("\nImage size (width, height):", size)

        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)

        if charuco_ids is not None and len(charuco_ids) > 3:

            # ✅ Convert Charuco → object/image points
            obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)

            if obj_pts is not None and img_pts is not None:
                objpoints.append(obj_pts)
                imgpoints.append(img_pts)
                print(f"✔ {os.path.basename(f)}")
        else:
            print(f"✖ {os.path.basename(f)}")

    if len(objpoints) < 5:
        print("❌ Not enough valid images"); return

    # ✅ Standard calibration
    ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
        objpoints,
        imgpoints,
        size,
        None,
        None
    )

    np.save("camera_matrix.npy", K)
    np.save("dist_coeffs.npy", D)

    print("\n✅ Calibration Done")
    print("\nCamera Matrix:\n", K)
    print("\nDistortion:\n", D)

    # Undistortion preview
    for f in files:
        img = cv2.imread(f)
        if img is None: continue

        undist = cv2.undistort(img, K, D)
        cv2.imshow("Undistorted", undist)

        if cv2.waitKey(300) == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    calibrate()