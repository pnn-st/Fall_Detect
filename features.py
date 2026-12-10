"""
Feature Engineering & Kinematics Equations for Fall & Accident Detection.
Implements all equations documented in fall_detection_equations.txt:
  1. Mid-shoulder, Mid-hip, Torso Length (L_ref) & Normalized Keypoints
  2. Normalized Velocity (vx, vy, v_total) & Acceleration (ax, ay, a_total)
  3. Torso Angle (theta) & Angular Velocity (omega)
  4. Bounding Box Aspect Ratio & Head-Hip / Hip-Ankle Relative Vertical Distances
  5. Linear Interpolation for Occluded Keypoints (1..5 frame gaps)
  6. Motion Energy (E_t) for Ground Immobility / Slow Slump Detection
"""
from __future__ import annotations

import numpy as np

from config import COCO_FLIP_PAIRS, INTERP_MAX_GAP, KEYPOINT_CONF_THRESH

EPS = 1e-6


def interpolate_keypoints(
    kpts_seq: np.ndarray,
    conf_thresh: float = KEYPOINT_CONF_THRESH,
    max_gap: int = INTERP_MAX_GAP,
) -> np.ndarray:
    """
    Linearly interpolate missing/low-confidence keypoints across short gaps (1..max_gap frames).
    Input shape: (T, 17, 3) -> [x, y, conf]
    """
    out = kpts_seq.astype(np.float32).copy()
    T, J, _ = out.shape
    if T < 3:
        return out

    for j in range(J):
        valid = (out[:, j, 2] >= conf_thresh) & (
            (out[:, j, 0] > 0.0) | (out[:, j, 1] > 0.0)
        )
        valid_idx = np.where(valid)[0]
        if len(valid_idx) < 2:
            continue

        for k in range(len(valid_idx) - 1):
            t0 = valid_idx[k]
            t1 = valid_idx[k + 1]
            gap = t1 - t0 - 1
            if 1 <= gap <= max_gap:
                p0 = out[t0, j, :2]
                p1 = out[t1, j, :2]
                c_interp = 0.5 * (out[t0, j, 2] + out[t1, j, 2])
                for t in range(t0 + 1, t1):
                    alpha = (t - t0) / float(t1 - t0)
                    out[t, j, :2] = p0 + alpha * (p1 - p0)
                    out[t, j, 2] = c_interp

    return out


def _safe_midpoint(
    kpts: np.ndarray,
    idx_a: int,
    idx_b: int,
    conf_thresh: float = KEYPOINT_CONF_THRESH,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute midpoint (x, y) and validity mask across T frames for a pair of joints.
    Falls back to whichever joint is valid if only one is visible.
    """
    T = kpts.shape[0]
    va = (kpts[:, idx_a, 2] >= conf_thresh) & (
        (kpts[:, idx_a, 0] > 0) | (kpts[:, idx_a, 1] > 0)
    )
    vb = (kpts[:, idx_b, 2] >= conf_thresh) & (
        (kpts[:, idx_b, 0] > 0) | (kpts[:, idx_b, 1] > 0)
    )
    both = va & vb
    only_a = va & (~vb)
    only_b = (~va) & vb
    valid = va | vb

    mid = np.zeros((T, 2), dtype=np.float32)
    mid[both] = 0.5 * (kpts[both, idx_a, :2] + kpts[both, idx_b, :2])
    mid[only_a] = kpts[only_a, idx_a, :2]
    mid[only_b] = kpts[only_b, idx_b, :2]
    return mid, valid


def _fill_point_series(pts: np.ndarray, valid: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Fill invalid frames in a (T, 2) series using nearest valid frame or fallback."""
    out = pts.copy()
    T = len(out)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return fallback.copy()

    # Forward/backward fill edges and linearly interpolate internal missing frames
    for c in range(2):
        out[:, c] = np.interp(np.arange(T), idx, pts[idx, c])
    return out


def extract_sequence_features(
    kpts_seq: np.ndarray,
    bbox_seq: np.ndarray,
    fps: float = 30.0,
    conf_thresh: float = KEYPOINT_CONF_THRESH,
    interpolate: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Convert raw keypoint sequence (T, 17, 3) and bbox sequence (T, 4) into:
      - features: (T, 55) float32 array (scale-invariant, NaN-free)
      - metrics: dict of physical metrics per frame for State Machine / debugging
    """
    T = kpts_seq.shape[0]
    if T == 0:
        return np.zeros((0, 55), dtype=np.float32), {}

    kpts = interpolate_keypoints(kpts_seq, conf_thresh=conf_thresh) if interpolate else kpts_seq.astype(np.float32).copy()
    bboxes = bbox_seq.astype(np.float32)

    dt = 1.0 / max(float(fps), 1.0)

    # Bounding box geometry
    bw = np.maximum(bboxes[:, 2] - bboxes[:, 0], 1.0)
    bh = np.maximum(bboxes[:, 3] - bboxes[:, 1], 1.0)
    bbox_center = np.stack(
        [0.5 * (bboxes[:, 0] + bboxes[:, 2]), 0.5 * (bboxes[:, 1] + bboxes[:, 3])],
        axis=1,
    )
    bbox_top = np.stack(
        [0.5 * (bboxes[:, 0] + bboxes[:, 2]), bboxes[:, 1] + 0.15 * bh], axis=1
    )
    bbox_upper = np.stack(
        [0.5 * (bboxes[:, 0] + bboxes[:, 2]), bboxes[:, 1] + 0.25 * bh], axis=1
    )
    bbox_lower = np.stack(
        [0.5 * (bboxes[:, 0] + bboxes[:, 2]), bboxes[:, 1] + 0.55 * bh], axis=1
    )
    bbox_bottom = np.stack(
        [0.5 * (bboxes[:, 0] + bboxes[:, 2]), bboxes[:, 3] - 0.05 * bh], axis=1
    )

    # 1. Mid-shoulder (S), Mid-hip (H), Head (Nose/Eyes/Ears), Mid-ankle (A)
    S_raw, S_valid = _safe_midpoint(kpts, 5, 6, conf_thresh)
    H_raw, H_valid = _safe_midpoint(kpts, 11, 12, conf_thresh)
    A_raw, A_valid = _safe_midpoint(kpts, 15, 16, conf_thresh)

    # Head: prefer Nose (0), fallback to average of visible head joints (0..4)
    head_raw = np.zeros((T, 2), dtype=np.float32)
    head_valid = np.zeros(T, dtype=bool)
    for t in range(T):
        if kpts[t, 0, 2] >= conf_thresh and (kpts[t, 0, 0] > 0 or kpts[t, 0, 1] > 0):
            head_raw[t] = kpts[t, 0, :2]
            head_valid[t] = True
        else:
            vis = [
                kpts[t, j, :2]
                for j in range(5)
                if kpts[t, j, 2] >= conf_thresh and (kpts[t, j, 0] > 0 or kpts[t, j, 1] > 0)
            ]
            if vis:
                head_raw[t] = np.mean(vis, axis=0)
                head_valid[t] = True

    S = _fill_point_series(S_raw, S_valid, bbox_upper)
    H = _fill_point_series(H_raw, H_valid, bbox_lower)
    head = _fill_point_series(head_raw, head_valid, bbox_top)
    A = _fill_point_series(A_raw, A_valid, bbox_bottom)

    # 1.2 Torso length L_t and stable reference scale L_ref
    L_t = np.sqrt((S[:, 0] - H[:, 0]) ** 2 + (S[:, 1] - H[:, 1]) ** 2) + EPS
    valid_torso = S_valid & H_valid & (L_t > 8.0)

    # Running robust scale (75th percentile of valid torso lengths or fallback to 0.35*bbox_diag)
    bbox_diag = np.sqrt(bw**2 + bh**2)
    if np.any(valid_torso):
        ref_scale = float(np.percentile(L_t[valid_torso], 75))
    else:
        ref_scale = float(np.median(0.35 * bbox_diag))
    ref_scale = max(ref_scale, 12.0)

    # Use per-frame scale softly anchored to ref_scale (prevents shrinkage when falling toward camera)
    L_ref = np.maximum(0.5 * L_t + 0.5 * ref_scale, 0.5 * ref_scale)

    # 1.3 Relative Normalized Keypoints (17 * 2 = 34 features)
    kp_valid = (kpts[:, :, 2] >= conf_thresh) & (
        (kpts[:, :, 0] > 0) | (kpts[:, :, 1] > 0)
    )
    x_hat = np.where(kp_valid, (kpts[:, :, 0] - H[:, None, 0]) / L_ref[:, None], 0.0)
    y_hat = np.where(kp_valid, (kpts[:, :, 1] - H[:, None, 1]) / L_ref[:, None], 0.0)
    x_hat = np.clip(x_hat, -5.0, 5.0)
    y_hat = np.clip(y_hat, -5.0, 5.0)
    norm_kpts = np.stack([x_hat, y_hat], axis=2).reshape(T, 34)

    # 2. Velocity & Acceleration (normalized by L_ref and dt)
    def _vel_acc(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        vx = np.zeros(T, dtype=np.float32)
        vy = np.zeros(T, dtype=np.float32)
        if T > 1:
            vx[1:] = (pts[1:, 0] - pts[:-1, 0]) / (L_ref[1:] * dt)
            vy[1:] = (pts[1:, 1] - pts[:-1, 1]) / (L_ref[1:] * dt)
        vx = np.clip(vx, -15.0, 15.0)
        vy = np.clip(vy, -15.0, 15.0)
        v_tot = np.sqrt(vx**2 + vy**2)

        ax = np.zeros(T, dtype=np.float32)
        ay = np.zeros(T, dtype=np.float32)
        if T > 2:
            ax[1:] = (vx[1:] - vx[:-1]) / dt
            ay[1:] = (vy[1:] - vy[:-1]) / dt
        ax = np.clip(ax, -80.0, 80.0)
        ay = np.clip(ay, -80.0, 80.0)
        a_tot = np.sqrt(ax**2 + ay**2)
        # Scale down accelerations to keep feature magnitudes balanced
        return vx, vy, v_tot, ax / 10.0, ay / 10.0, a_tot / 10.0

    vx_head, vy_head, vt_head, ax_head, ay_head, at_head = _vel_acc(head)
    vx_S, vy_S, vt_S, _, _, _ = _vel_acc(S)
    vx_H, vy_H, vt_H, ax_H, ay_H, at_H = _vel_acc(H)

    # 3. Torso Angle (theta in degrees) & Angular Velocity (omega in deg/sec)
    dx_torso = S[:, 0] - H[:, 0]
    dy_torso = H[:, 1] - S[:, 1]  # Inverted because OpenCV y points down
    theta_deg = np.degrees(np.arctan2(np.abs(dx_torso), dy_torso))
    omega_deg = np.zeros(T, dtype=np.float32)
    if T > 1:
        omega_deg[1:] = (theta_deg[1:] - theta_deg[:-1]) / dt
    omega_deg = np.clip(omega_deg, -540.0, 540.0)

    # 4. Aspect Ratio & Relative Vertical Distances
    aspect_ratio = np.clip(bw / (bh + EPS), 0.0, 5.0)
    d_head_hip = np.clip((H[:, 1] - head[:, 1]) / L_ref, -3.0, 3.0)
    d_hip_ankle = np.clip((A[:, 1] - H[:, 1]) / L_ref, -3.0, 3.0)

    # 6.3 Motion Energy E_t (normalized mean joint displacement per frame)
    motion_energy = np.zeros(T, dtype=np.float32)
    if T > 1:
        both_vis = kp_valid[1:] & kp_valid[:-1]
        disp = np.sqrt(
            (kpts[1:, :, 0] - kpts[:-1, :, 0]) ** 2
            + (kpts[1:, :, 1] - kpts[:-1, :, 1]) ** 2
        ) / L_ref[1:, None]
        valid_counts = np.maximum(both_vis.sum(axis=1), 1)
        motion_energy[1:] = np.where(
            both_vis.sum(axis=1) > 0,
            (disp * both_vis).sum(axis=1) / valid_counts,
            np.sqrt(
                (bbox_center[1:, 0] - bbox_center[:-1, 0]) ** 2
                + (bbox_center[1:, 1] - bbox_center[:-1, 1]) ** 2
            )
            / L_ref[1:],
        )
    motion_energy = np.clip(motion_energy, 0.0, 5.0)

    # Assemble 55-dim feature matrix:
    #   34 (norm_kpts) + 9 (velocities) + 6 (accelerations) + 6 (geometry/angle/energy) = 55
    kinematics = np.stack(
        [
            vx_head, vy_head, vt_head,
            vx_S, vy_S, vt_S,
            vx_H, vy_H, vt_H,
            ax_head, ay_head, at_head,
            ax_H, ay_H, at_H,
            theta_deg / 90.0,
            omega_deg / 180.0,
            aspect_ratio,
            d_head_hip,
            d_hip_ankle,
            motion_energy,
        ],
        axis=1,
    ).astype(np.float32)

    features = np.concatenate([norm_kpts, kinematics], axis=1).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    metrics = {
        "torso_angle": theta_deg.astype(np.float32),
        "angular_velocity": omega_deg.astype(np.float32),
        "aspect_ratio": aspect_ratio.astype(np.float32),
        "motion_energy": motion_energy.astype(np.float32),
        "d_head_hip": d_head_hip.astype(np.float32),
        "vy_hip": vy_H.astype(np.float32),
        "v_total_hip": vt_H.astype(np.float32),
        "vy_head": vy_head.astype(np.float32),
    }
    return features, metrics


def auto_localize_fall_interval(
    kpts_seq: np.ndarray,
    bbox_seq: np.ndarray,
    fps: float = 30.0,
) -> tuple[int, int]:
    """
    Automatically localize (start_fall, end_fall) in a known-fall clip that lacks
    frame-level annotations (e.g., UR Fall dataset_videos/fall-*.mp4).
    Uses peak downward velocity + angular change + torso angle transition.
    """
    T = kpts_seq.shape[0]
    if T <= 25:
        return 0, max(T - 1, 0)

    _, m = extract_sequence_features(kpts_seq, bbox_seq, fps=fps)

    # Smooth signals lightly with 5-frame moving average
    kernel = np.ones(5, dtype=np.float32) / 5.0
    vy_comb = np.maximum(0.0, 0.5 * m["vy_head"] + 0.5 * m["vy_hip"])
    vy_smooth = np.convolve(vy_comb, kernel, mode="same")
    ang_rate = np.convolve(np.abs(m["angular_velocity"]) / 90.0, kernel, mode="same")
    theta = np.convolve(m["torso_angle"], kernel, mode="same")
    aspect = np.convolve(m["aspect_ratio"], kernel, mode="same")

    # Fall impact score combines rapid downward motion + rapid body rotation
    impact_score = vy_smooth + 0.6 * ang_rate

    # Ignore first 3 and last 3 frames to avoid edge artifacts
    margin = min(3, T // 6)
    search_slice = impact_score[margin : T - margin]
    peak = int(np.argmax(search_slice)) + margin

    # Trace backwards to find where the fall begins (within 0.7s before peak)
    max_back = int(round(0.7 * fps))
    start_idx = max(0, peak - int(round(0.45 * fps)))
    for t in range(peak, max(0, peak - max_back), -1):
        if vy_smooth[t] < 0.25 * vy_smooth[peak] and theta[t] < 40.0:
            start_idx = t
            break

    # Trace forwards to find where person finishes hitting the ground (within 1.0s after peak)
    max_fwd = int(round(1.0 * fps))
    end_idx = min(T - 1, peak + int(round(0.55 * fps)))
    for t in range(peak, min(T, peak + max_fwd)):
        if (theta[t] > 60.0 or aspect[t] > 1.0) and vy_smooth[t] < 0.2 * max(vy_smooth[peak], 0.5):
            end_idx = min(T - 1, t + int(round(0.2 * fps)))
            break

    # Ensure minimum span of 18 frames (~0.6s) so sliding window catches it cleanly
    if end_idx - start_idx < 18:
        center = (start_idx + end_idx) // 2
        start_idx = max(0, center - 10)
        end_idx = min(T - 1, start_idx + 20)

    return int(start_idx), int(end_idx)


def augment_raw_window(
    kpts_win: np.ndarray,
    bbox_win: np.ndarray,
    rng: np.random.Generator,
    frame_width: float = 640.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Physically consistent augmentations on raw (T, 17, 3) keypoints and (T, 4) bboxes:
      1. Horizontal flip (mirror x + swap COCO left/right joint pairs)
      2. Speed perturbation (0.85x .. 1.15x temporal resampling)
      3. Keypoint dropout (simulate occlusion from bushes/walkers/pushing)
      4. Small Gaussian jitter (simulate far-field pose noise)
    """
    kpts = kpts_win.astype(np.float32).copy()
    bboxes = bbox_win.astype(np.float32).copy()
    T = kpts.shape[0]

    # 1. Horizontal Flip (50%)
    if rng.random() < 0.5:
        valid = kpts[:, :, 2] >= KEYPOINT_CONF_THRESH
        kpts[:, :, 0] = np.where(valid, frame_width - kpts[:, :, 0], 0.0)
        for left_i, right_i in COCO_FLIP_PAIRS:
            tmp = kpts[:, left_i, :].copy()
            kpts[:, left_i, :] = kpts[:, right_i, :]
            kpts[:, right_i, :] = tmp
        x1_new = frame_width - bboxes[:, 2]
        x2_new = frame_width - bboxes[:, 0]
        bboxes[:, 0] = x1_new
        bboxes[:, 2] = x2_new

    # 2. Temporal Speed Perturbation (40%)
    if rng.random() < 0.4 and T >= 8:
        scale = float(rng.uniform(0.85, 1.15))
        # Resample around window center so the end of the window stays aligned
        src_t = np.linspace(0, T - 1, T)
        shifted = (src_t - (T - 1)) * scale + (T - 1)
        shifted = np.clip(shifted, 0.0, float(T - 1))
        new_kpts = np.zeros_like(kpts)
        for j in range(17):
            for c in range(3):
                new_kpts[:, j, c] = np.interp(shifted, src_t, kpts[:, j, c])
        new_bboxes = np.zeros_like(bboxes)
        for c in range(4):
            new_bboxes[:, c] = np.interp(shifted, src_t, bboxes[:, c])
        kpts, bboxes = new_kpts, new_bboxes

    # 3. Random Keypoint Dropout / Occlusion (40%)
    if rng.random() < 0.4:
        n_drop_joints = int(rng.integers(1, 4))
        drop_joints = rng.choice(17, size=n_drop_joints, replace=False)
        for j in drop_joints:
            t_start = int(rng.integers(0, max(T - 4, 1)))
            span = int(rng.integers(1, min(6, T - t_start + 1)))
            kpts[t_start : t_start + span, j, :] = 0.0

    # 4. Small Coordinate Jitter (50%)
    if rng.random() < 0.5:
        bh_med = max(float(np.median(bboxes[:, 3] - bboxes[:, 1])), 20.0)
        sigma = 0.008 * bh_med
        noise = rng.normal(0.0, sigma, size=(T, 17, 2)).astype(np.float32)
        valid = kpts[:, :, 2] >= KEYPOINT_CONF_THRESH
        kpts[:, :, :2] = np.where(valid[:, :, None], kpts[:, :, :2] + noise, 0.0)

    return kpts, bboxes
