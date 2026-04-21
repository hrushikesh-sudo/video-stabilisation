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
    return [logm(R) for R in R_list]



def solve_optimization(r_list, K, w, h,
                  w0=1.0, w1=10.0, w2=50.0, w3=100,
                  bound=0.5, margin=1):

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
    # OBJECTIVE: weighted sum of all terms
    # =========================================================
    prob += (
        w0 * pulp.lpSum(t0[i][j] for i in range(N) for j in range(3)) +
        w1 * pulp.lpSum(t1[i][j] for i in range(N-1) for j in range(3)) +
        w2 * pulp.lpSum(t2[i][j] for i in range(N-2) for j in range(3)) +
        w3 * pulp.lpSum(t3[i][j] for i in range(N-3) for j in range(3))
    )

    # =========================================================
    # TERM 0: w0|δ_n|
    # =========================================================
    for i in range(N):
        for j in range(3):
            prob += delta[i][j] <= t0[i][j]
            prob += -delta[i][j] <= t0[i][j]

    # =========================================================
    # TERM 1
    # w1|δ_{n+1} + r_{n+1} - δ_n|
    # =========================================================
    for i in range(N-1):
        # j = 0 (alpha)
        expr = delta[i+1][0] + r_list[i+1][2][1] - delta[i][0]
        prob += expr <= t1[i][0]
        prob += -expr <= t1[i][0]

        # j = 1 (beta)
        expr = delta[i+1][1] + r_list[i+1][0][2] - delta[i][1]
        prob += expr <= t1[i][1]
        prob += -expr <= t1[i][1]

        # j = 2 (gamma)
        expr = delta[i+1][2] + r_list[i+1][1][0] - delta[i][2]
        prob += expr <= t1[i][2]
        prob += -expr <= t1[i][2]

    # =========================================================
    # TERM 2 w2
    # =========================================================
    for i in range(N-2):
        expr = (
            delta[i+2][0] + r_list[i+2][2][1]
            - 2*delta[i+1][0] - r_list[i+1][2][1]
            + delta[i][0]
        )
        prob += expr <= t2[i][0]
        prob += -expr <= t2[i][0]

        expr = (
            delta[i+2][1] + r_list[i+2][0][2]
            - 2*delta[i+1][1] - r_list[i+1][0][2]
            + delta[i][1]
        )
        prob += expr <= t2[i][1]
        prob += -expr <= t2[i][1]

        expr = (
            delta[i+2][2] + r_list[i+2][1][0]
            - 2*delta[i+1][2] - r_list[i+1][1][0]
            + delta[i][2]
        )
        prob += expr <= t2[i][2]
        prob += -expr <= t2[i][2]

    # =========================================================
    # TERM 3 w3
    # =========================================================
    for i in range(N-3):
        # j = 0 (alpha)
        expr = (
            delta[i+3][0] + r_list[i+3][2][1]
            - 3*delta[i+2][0] - 2*r_list[i+2][2][1]
            + 3*delta[i+1][0] + r_list[i+1][2][1]
            - delta[i][0]
        )
        prob += expr <= t3[i][0]
        prob += -expr <= t3[i][0]

        # j = 1 (beta)
        expr = (
            delta[i+3][1] + r_list[i+3][0][2]
            - 3*delta[i+2][1] - 2*r_list[i+2][0][2]
            + 3*delta[i+1][1] + r_list[i+1][0][2]
            - delta[i][1]
        )
        prob += expr <= t3[i][1]
        prob += -expr <= t3[i][1]

        # j = 2 (gamma)
        expr = (
            delta[i+3][2] + r_list[i+3][1][0]
            - 3*delta[i+2][2] - 2*r_list[i+2][1][0]
            + 3*delta[i+1][2] + r_list[i+1][1][0]
            - delta[i][2]
        )
        prob += expr <= t3[i][2]
        prob += -expr <= t3[i][2]


    f  = float(K[0, 0])
    ox = float(K[0, 2])
    oy = float(K[1, 2])

    w=w *margin
    h=h *margin
    corners = [
        (-w / 2, - h / 2),
        ( w / 2, - h / 2),
        ( w / 2,   h / 2),
        (-w / 2,   h / 2)
    ]
    
    for n in range(N):

        da = delta[n][0]
        db = delta[n][1]
        dg = delta[n][2]

        for (ax, ay) in corners:

            # shift to optical center
            x = ax - ox
            y = ay - oy

            # ===============================
            # Eq. (15) and (16)
            # ===============================
            c1 = (2 * ax / f) * y + (w / (2 * f)) * x
            c2 = f -(2 * ax / f) * x - (w / (2 * f)) * x
            c3 = -y

            expr = c1 * da + c2 * db + c3 * dg

            prob += expr >= 0   # Eq (15)

            c1 = (2 * ax / f) * y - (w / (2 * f)) * x
            c2 = f -(2 * ax / f) * x + (w / (2 * f)) * x
            c3 = -y

            expr = c1 * da + c2 * db + c3 * dg
            prob += expr <= 0   # Eq (16)

            # ===============================
            # Eq. (17) and (18)
            # ===============================
            c1 = -f + (2 * ay / f) * y - (h / (2 * f)) * y
            c2 = -(2 * ay / f) * x + (h / (2 * f)) * x
            c3 = x

            expr = c1 * da + c2 * db + c3 * dg

            prob += expr >= 0   # Eq (17)

            c1 = -f + (2 * ay / f) * y + (h / (2 * f)) * y
            c2 = -(2 * ay / f) * x - (h / (2 * f)) * x
            c3 = x

            expr = c1 * da + c2 * db + c3 * dg

            prob += expr <= 0   # Eq (18)

            

    # =========================================================
    # SOLVE
    # =========================================================
    prob.solve(pulp.PULP_CBC_CMD(msg=0))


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
    print("Mean |δ|        :", np.mean(np.abs(np.c_[dalpha, dbeta, dgamma]), axis=0))
    print("================================\n")

    return delta_np


# =========================================================
# 5. Homographies
# =========================================================
def compute_homographies(delta, K):
    K_inv = np.linalg.inv(K)
    return [K @ rodrigues(d) @ K_inv for d in delta]


# =========================================================
# 6. Warp
# =========================================================
def warp_frames(frames, H_list):
    h, w = frames[0].shape[:2]
    return [
        cv2.warpPerspective(frames[i], H_list[i], (w, h))
        if i < len(H_list) else frames[i]
        for i in range(len(frames))
    ]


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
    return data[:, 1:4]


# =========================================================
# MAIN
# =========================================================
video_path = r"D:\BTP\4\Camera\video.mp4"
gyro_path = r"D:\BTP\4\gyro-4.csv"
output_path = "stabilized.mp4"

frames, fps = read_video(video_path)
gyro_data = read_gyro(gyro_path)


h, w = frames[0].shape[:2]

scale_x = w / 1600
scale_y = h / 1200

K = np.array([
    [1317.67589 * scale_x, 0, 799.5 * scale_x],
    [0, 1305.40601 * scale_y, 599.5 * scale_y],
    [0, 0, 1]
])

N = min(len(frames), len(gyro_data))
frames = frames[:N]
gyro_data = gyro_data[:N]

print("Computing rotations...")
R_list = compute_frame_rotations(gyro_data)

print("Log mapping...")
r_list = log_map_rotations(R_list)

r_array = np.array(r_list)

mean_matrix = np.mean(r_array, axis=0)

print("Mean r (element-wise average):\n", mean_matrix)

print("Optimizing (PuLP)...")
delta = solve_optimization(r_list, K, w, h)


print("Homographies...")
H_list = compute_homographies(delta, K)

print("Warping...")
stabilized = warp_frames(frames, H_list)

print("Saving...")
write_video(stabilized, output_path, fps)

print("Done!")
