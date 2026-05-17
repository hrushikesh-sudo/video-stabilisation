import numpy as np
import cv2
import pulp


# =========================================================
# Rodrigues  R = exp([theta]_x)
# =========================================================
def rodrigues(theta):
    angle = np.linalg.norm(theta)
    if angle < 1e-12:
        return np.eye(3)
    axis = theta / angle
    T = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * T + (1 - np.cos(angle)) * (T @ T)


# =========================================================
# LP for one chunk of frames.
#
# Variables: cumulative log-correction delta_n in (alpha, beta, gamma).
# Objective (paper eq. 9, three axes decoupled via Lemma 1):
#   w0|p_n| + w1|Δp + h_{n+1}| + w2|Δ²p + Δh_{n+1}| + w3|Δ³p + Δ²h_{n+1}|
# where p_n is the *cumulative* correction and h_n is the per-frame increment.
# Crop constraints linearize P_n ≈ I + K Δr K⁻¹ on the four crop-window corners.
# =========================================================
def solve_chunk(r_chunk, K, W, H,
                w0=0.01, w1=1.0, w2=10.0, w3=100.0,
                margin=0.3,
                bound=0.15):
    """
    r_chunk     : (N, 3) per-frame Euler increments.
    bound       : hard cap on |delta_n| per axis (radians). Without this, the LP
                  fully cancels cumulative motion (tripod mode) — and because the
                  crop constraint is linearized around delta=0, a large delta
                  passes the *linear* check while the actual non-linear warp
                  rotates the frame visibly. Cap delta to keep the linearization
                  valid (~0.15 rad ≈ 8.6°).
    """
    N = len(r_chunk)
    prob = pulp.LpProblem("SO3_Stabilization", pulp.LpMinimize)

    delta = pulp.LpVariable.dicts(
        "delta", (range(N), range(3)),
        lowBound=-bound, upBound=bound,
    )

    t0 = pulp.LpVariable.dicts("t0", (range(N),     range(3)), lowBound=0)
    t1 = pulp.LpVariable.dicts("t1", (range(N - 1), range(3)), lowBound=0)
    t2 = pulp.LpVariable.dicts("t2", (range(N - 2), range(3)), lowBound=0)
    t3 = pulp.LpVariable.dicts("t3", (range(N - 3), range(3)), lowBound=0)

    prob += (
        w0 * pulp.lpSum(t0[i][j] for i in range(N)     for j in range(3)) +
        w1 * pulp.lpSum(t1[i][j] for i in range(N - 1) for j in range(3)) +
        w2 * pulp.lpSum(t2[i][j] for i in range(N - 2) for j in range(3)) +
        w3 * pulp.lpSum(t3[i][j] for i in range(N - 3) for j in range(3))
    )

    # Term 0: |delta_n|
    for n in range(N):
        for j in range(3):
            prob += delta[n][j] <= t0[n][j]
            prob += -delta[n][j] <= t0[n][j]

    # Term 1: |delta_{n+1} - delta_n + r_{n+1}|
    for n in range(N - 1):
        for j in range(3):
            e = delta[n + 1][j] - delta[n][j] + r_chunk[n + 1, j]
            prob += e <= t1[n][j]
            prob += -e <= t1[n][j]

    # Term 2: |delta_{n+2} - 2 delta_{n+1} + delta_n + (r_{n+2} - r_{n+1})|
    for n in range(N - 2):
        for j in range(3):
            e = (delta[n + 2][j] - 2 * delta[n + 1][j] + delta[n][j]
                 + r_chunk[n + 2, j] - r_chunk[n + 1, j])
            prob += e <= t2[n][j]
            prob += -e <= t2[n][j]

    # Term 3: |Δ³δ + Δ²r| with r coefs (1, -2, 1, 0) — telescoped from cumulative h.
    for n in range(N - 3):
        for j in range(3):
            e = (delta[n + 3][j] - 3 * delta[n + 2][j] + 3 * delta[n + 1][j] - delta[n][j]
                 + r_chunk[n + 3, j] - 2 * r_chunk[n + 2, j] + r_chunk[n + 1, j])
            prob += e <= t3[n][j]
            prob += -e <= t3[n][j]

    # Crop constraints: keep all 4 corners of a centered margin-sized crop window
    # inside the original image after applying the linearized correction.
    f  = float(K[0, 0])
    ox = float(K[0, 2])
    oy = float(K[1, 2])

    cw, ch = W * margin, H * margin
    corners = [
        ((W - cw) / 2, (H - ch) / 2),
        ((W + cw) / 2, (H - ch) / 2),
        ((W + cw) / 2, (H + ch) / 2),
        ((W - cw) / 2, (H + ch) / 2),
    ]

    for n in range(N):
        for ax, ay in corners:
            sx, sy = ax - ox, ay - oy
            # Linearized small-angle warp deltas in image coords.
            dx_expr = (delta[n][0] * (2*ax * sy / f + W*sx/2/f)
                       + delta[n][1] * (f - 2*ax * sx / f - W*sx/2/f)
                       + delta[n][2] * (-sy))
            prob += dx_expr >= 0

            dx_expr = (delta[n][0] * (2*ax * sy / f - W*sx/2/f)
                       + delta[n][1] * (f - 2*ax * sx / f + W*sx/2/f)
                       + delta[n][2] * (-sy))
            prob += dx_expr <= 0

            dy_expr = (delta[n][0] * (-f + 2*ay * sy / f - H*sy/2/f)
                       + delta[n][1] * (- 2*ay * sy / f+ H*sx/2/f)
                       + delta[n][2] * (sx))
            prob += dy_expr >= 0

            dy_expr = (delta[n][0] * (-f + 2*ay * sy / f + H*sy/2/f)
                       + delta[n][1] * (- 2*ay * sy / f- H*sx/2/f)
                       + delta[n][2] * (sx))
            prob += dy_expr <= 0

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"LP did not solve to optimality: {pulp.LpStatus[status]}")

    delta_np = np.zeros((N, 3))
    for n in range(N):
        for j in range(3):
            v = pulp.value(delta[n][j])
            delta_np[n, j] = 0.0 if v is None else float(v)*1e6
    return delta_np


# =========================================================
# Compose correction homographies P_n = K · Rodrigues(delta_n) · K⁻¹.
# P_n is the *stabilized → original* mapping per paper eq. (20),
# so it must be passed to cv2.warpPerspective with WARP_INVERSE_MAP.
# =========================================================
def compute_homographies(delta, K):
    K_inv = np.linalg.inv(K)
    return [K @ rodrigues(d) @ K_inv for d in delta]


def warp_frames(frames, P_list, zoom=1.05):
    h, w = frames[0].shape[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    out = []

    for i, frame in enumerate(frames):

        if i < len(P_list):
            warped = cv2.warpPerspective(
                frame,
                P_list[i],
                (w, h),
                flags=flags
            )
        else:
            warped = frame

        # =====================================================
        # compulsory zoom
        # =====================================================
        new_w = int(w * zoom)
        new_h = int(h * zoom)

        zoomed = cv2.resize(warped, (new_w, new_h))

        # center crop back to original size
        x1 = (new_w - w) // 2
        y1 = (new_h - h) // 2

        cropped = zoomed[y1:y1+h, x1:x1+w]

        out.append(cropped)

    return out

# =========================================================
# IO
# =========================================================
def read_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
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
    return data[:, 1:]  # drop timestamp column


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    # Camera intrinsic for the 1920x1080 capture pipeline.
    K = np.array([
        [1370,    0, 960],
        [   0, 1370, 540],
        [   0,    0,   1]
    ], dtype=np.float32)

    for i in range(14, 15):
        try:
            video_path  = rf"D:\BTP\data\{i}\video.mp4"
            gyro_path   = rf"D:\BTP\data\{i}\gyro.csv"
            output_path = rf"D:\BTP\data\{i}\stab2.mp4"

            frames, fps = read_video(video_path)
            gyro_data   = read_gyro(gyro_path)  # per-frame Euler increments (radians)

            H, W = frames[0].shape[:2]
            print(f"Video {W}x{H} @ {fps:.2f} fps, {len(frames)} frames, gyro rows: {len(gyro_data)}")

            N = min(len(frames), len(gyro_data))
            frames = frames[:N]

            # Per-frame Euler vector from preprocessing IS log(R_n) up to sign — skip
            # the redundant Rodriguez → logm roundtrip the original code did.
            r_list = gyro_data[:N].astype(float)

            print("Solving LP...")
            delta = solve_chunk(r_list, K, W, H)
            print(f"  mean |delta|: {np.mean(np.abs(delta), axis=0)}")
            print(f"  max  |delta|: {np.max(np.abs(delta), axis=0)}")

            print("Composing correction homographies...")
            P_list = compute_homographies(delta, K)

            print("Warping...")
            stabilized = warp_frames(frames, P_list)

            print(f"Saving -> {output_path}")
            write_video(stabilized, output_path, fps)
            print(i, "Done.")
        except Exception as e:
            print(i, "Not Done:", repr(e))
