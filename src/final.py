import numpy as np
import cv2
from scipy.linalg import logm
import pulp
import time

# =========================================================
# 1. Rodrigues
# =========================================================
def rodrigues(theta):
    angle = np.linalg.norm(theta)
    if angle < 1e-8:
        return np.eye(3)

    axis = theta / angle

    T = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])

    return np.eye(3) + np.sin(angle)*T + (1-np.cos(angle))*(T @ T)


# =========================================================
# 2. Rotation from gyro displacement
# =========================================================
def compute_frame_rotations(gyro_data):
    return [rodrigues(-theta) for theta in gyro_data]


# =========================================================
# 3. Log map
# =========================================================
def log_map_rotations(R_list):
    r_vectors = []
    for R in R_list:
        r = np.real_if_close(logm(R), tol=1000).astype(float)
        # r = [[0, -gamma, beta], [gamma, 0, -alpha], [-beta, alpha, 0]]
        r_vectors.append([r[2, 1], r[0, 2], r[1, 0]])
    return np.asarray(r_vectors)




def solve_optimization(r_list, K, w, h,
                  w0=1.0, w1=10.0, w2=50.0, w3=100.0,
                  bound=0.2, margin=0.2):

    r_list = np.asarray(r_list, dtype=float)
    N = r_list.shape[0]

    prob = pulp.LpProblem("SO3_Stabilization", pulp.LpMinimize)

    # =========================================================
    # VARIABLES
    # =========================================================
    delta = pulp.LpVariable.dicts(
        "delta",
        (range(N), range(3)),
        lowBound=-bound,
        upBound=bound
    )

    # Slack variables
    t0 = pulp.LpVariable.dicts("t0", (range(N), range(3)), lowBound=0)
    t1 = pulp.LpVariable.dicts("t1", (range(N-1), range(3)), lowBound=0)
    t2 = pulp.LpVariable.dicts("t2", (range(N-2), range(3)), lowBound=0)
    t3 = pulp.LpVariable.dicts("t3", (range(N-3), range(3)), lowBound=0)

    # =========================================================
    # OBJECTIVE (EXACT FROM PAPER)
    # =========================================================
    prob += (
        w0 * pulp.lpSum(t0[i][j] for i in range(N) for j in range(3)) +
        w1 * pulp.lpSum(t1[i][j] for i in range(N-1) for j in range(3)) +
        w2 * pulp.lpSum(t2[i][j] for i in range(N-2) for j in range(3)) +
        w3 * pulp.lpSum(t3[i][j] for i in range(N-3) for j in range(3))
    )

    # =========================================================
    # TERM 0: |delta_n|
    # =========================================================
    for i in range(N):
        for j in range(3):
            prob += delta[i][j] <= t0[i][j]
            prob += -delta[i][j] <= t0[i][j]

    # =========================================================
    # TERM 1
    # |delta_{n+1} + r_{n+1} - delta_n|
    # =========================================================
    for i in range(N-1):
        for j in range(3):
            expr = delta[i+1][j] + r_list[i+1, j] - delta[i][j]
            prob += expr <= t1[i][j]
            prob += -expr <= t1[i][j]

    # =========================================================
    # TERM 2
    # =========================================================
    for i in range(N-2):
        for j in range(3):
            expr = (
                delta[i+2][j] + r_list[i+2, j]
                - 2*delta[i+1][j] - r_list[i+1, j]
                + delta[i][j]
            )
            prob += expr <= t2[i][j]
            prob += -expr <= t2[i][j]

    # =========================================================
    # TERM 3
    # =========================================================
    for i in range(N-3):
        for j in range(3):
            expr = (
                delta[i+3][j] + r_list[i+3, j]
                - 3*delta[i+2][j] - 2* r_list[i+2, j]
                + 3*delta[i+1][j] + r_list[i+1, j]
                - delta[i][j]
            )
            prob += expr <= t3[i][j]
            prob += -expr <= t3[i][j]



    
    

    # =========================================================
    # SOLVE
    # =========================================================
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    print("Solver status   :", pulp.LpStatus[status])


    # =========================================================
    # EXTRACT
    # =========================================================
    delta_np = np.zeros((N, 3))
    for i in range(N):
        for j in range(3):
            val = pulp.value(delta[i][j])
            delta_np[i, j] = 0 if val is None else float(val)

    # ============================================
    # Diagnostics (as per your request)
    # ============================================

    thetas = r_list
    dalpha = delta_np[:, 0]
    dbeta  = delta_np[:, 1]
    dgamma = delta_np[:, 2]



    print("\n========= DIAGNOSTICS =========")
    print("Mean |raw|      :", np.mean(np.abs(thetas), axis=0))
    print("Mean |delta|    :", np.mean(np.abs(np.c_[dalpha, dbeta, dgamma]), axis=0))
    print("Max |delta|:", np.max(np.abs(delta_np)))
    print("================================\n")

    return delta_np


# =========================================================
# 5. Homographies
# =========================================================
def compute_homographies(delta, K):
    K_inv = np.linalg.inv(K)
    return [K @ rodrigues(d) @ K_inv for d in delta]


import cv2
import numpy as np

def warp_frames(frames, H_list):
    h, w = frames[0].shape[:2]

    corners = np.array([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ], dtype=np.float32).reshape(-1,1,2)

    warped_corners_all = []

    # --- compute warped corners using inverse H ---
    for H in H_list:
        H_inv = np.linalg.inv(H)
        warped = cv2.perspectiveTransform(corners, H_inv)
        warped_corners_all.append(warped.reshape(-1,2))

    warped_corners_all = np.array(warped_corners_all)

    # --- intersection box (NOT union) ---
    xmin = np.max(warped_corners_all[:,:,0].min(axis=1))
    xmax = np.min(warped_corners_all[:,:,0].max(axis=1))
    ymin = np.max(warped_corners_all[:,:,1].min(axis=1))
    ymax = np.min(warped_corners_all[:,:,1].max(axis=1))

    xmin, xmax = int(np.ceil(xmin)), int(np.floor(xmax))
    ymin, ymax = int(np.ceil(ymin)), int(np.floor(ymax))

    crop_w = xmax - xmin
    crop_h = ymax - ymin

    warped_frames = []

    for i in range(len(frames)):
        H_inv = np.linalg.inv(H_list[i])

        warped = cv2.warpPerspective(
            frames[i],
            H_inv,
            (w, h),
            flags=cv2.INTER_LINEAR
        )

        # crop to valid region
        cropped = warped[ymin:ymax, xmin:xmax]

        warped_frames.append(cropped)

    return warped_frames
# =========================================================
# IO
# =========================================================
def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)

    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)

    cap.release()
    return frames, fps


def write_video(frames, path, fps):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()


def read_gyro(path):
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    return data[:, 4:]


# =========================================================
# MAIN
# =========================================================
video_path = r"D:\BTP\4\output.mp4"
gyro_path = r"D:\BTP\4\output.csv"
output_path = "stabilized.mp4"

frames, fps = read_video(video_path)
gyro_data = read_gyro(gyro_path)

K = np.array([
    [1234.1270, 0, 795],
    [0, 1231.488, 621],
    [0, 0, 1]
])

h, w = frames[0].shape[:2]
print(h, w)
N = min(len(frames), len(gyro_data))

N = int(N/2)

frames = frames[:N]
gyro_data = gyro_data[:N]

print("Computing rotations...")
R_list = compute_frame_rotations(gyro_data)

print("Log mapping...")
r_list = log_map_rotations(R_list)

print("Optimizing (PuLP)...")
delta = solve_optimization(r_list, K, w, h)

print("Homographies...")
H_list = compute_homographies(delta, K)

print("Warping...")
stabilized = warp_frames(frames, H_list)

print("Saving...")
write_video(stabilized, output_path, fps)

print("Done!")
