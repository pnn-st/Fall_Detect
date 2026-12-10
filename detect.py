"""
Step 4: Real-time & Video Fall Detection Inference Pipeline.
Combines:
  - YOLO-Pose + Multi-Person Tracker (BoT-SORT / ByteTrack)
  - Per-track_id 30-frame buffer + Feature Extraction (exact equations)
  - Trained Sequence Model (FallNet)
  - Layer-2 State Machine (Dynamic Fall Alert + Slow Slump Alert + Bending Filter)

Supports video files, webcam (--source 0), or RTSP streams (--source rtsp://...).
"""
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    BEST_MODEL_PATH,
    DEFAULT_IMGSZ,
    DEFAULT_POSE_MODEL,
    TARGET_FPS,
    WINDOW_SIZE,
)
from features import extract_sequence_features
from model import build_model
from state_machine import FallStateMachine

# COCO skeleton connections for visualization
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

STATUS_COLORS = {
    "NORMAL": (60, 200, 60),             # Green
    "POTENTIAL_FALL": (0, 180, 255),     # Orange
    "FALL_RECOVERED": (0, 220, 220),     # Yellow
    "FALL_ALERT": (0, 0, 255),           # Red
    "SLOW_SLUMP_ALERT": (0, 0, 220),     # Dark Red
}


def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, color: tuple[int, int, int]) -> None:
    for i, j in SKELETON_EDGES:
        if kpts[i, 2] >= 0.25 and kpts[j, 2] >= 0.25:
            p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            if p1[0] > 0 and p1[1] > 0 and p2[0] > 0 and p2[1] > 0:
                cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)
    for j in range(17):
        if kpts[j, 2] >= 0.25 and kpts[j, 0] > 0 and kpts[j, 1] > 0:
            cv2.circle(frame, (int(kpts[j, 0]), int(kpts[j, 1])), 3, color, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fall & Accident Detection on video / webcam / RTSP")
    parser.add_argument("--source", type=str, required=True, help="Video path, webcam index ('0'), or RTSP URL")
    parser.add_argument("--model-path", type=str, default=str(BEST_MODEL_PATH), help="Trained FallNet checkpoint")
    parser.add_argument("--pose-model", type=str, default=DEFAULT_POSE_MODEL, help="YOLO-Pose weights (e.g. yolo11s-pose.pt or yolo11m-pose.pt)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference size (use 960/1280 for far-field CCTV)")
    parser.add_argument("--tracker", type=str, default="botsort.yaml", help="Ultralytics tracker config (botsort.yaml or bytetrack.yaml)")
    parser.add_argument("--threshold", type=float, default=-1.0, help="Override fall probability threshold")
    parser.add_argument("--save", type=str, default="", help="Optional output video path (e.g. output_demo.mp4)")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV preview window (headless mode)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_dev = "0" if torch.cuda.is_available() else "cpu"

    print(f"[Detect] Loading classifier: {args.model_path} on {device}")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    clf = build_model(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        arch=str(ckpt["arch"]),
    ).to(device)
    clf.load_state_dict(ckpt["model_state_dict"])
    clf.eval()

    feat_mean = ckpt["feat_mean"]
    feat_std = ckpt["feat_std"]
    window_size = int(ckpt.get("window_size", WINDOW_SIZE))
    threshold = args.threshold if args.threshold > 0 else float(ckpt["best_threshold"])

    print(f"[Detect] Loading YOLO-Pose: {args.pose_model} (imgsz={args.imgsz}, tracker={args.tracker})")
    pose_model = YOLO(args.pose_model)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 1.0 or np.isnan(orig_fps):
        orig_fps = TARGET_FPS
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Downsample high-FPS recordings (e.g., 120 FPS Montreal clips) to ~30 FPS for consistent timing
    step = max(1, int(round(orig_fps / TARGET_FPS))) if not isinstance(src, int) else 1
    eff_fps = orig_fps / step

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, eff_fps, (width, height))
        print(f"[Detect] Saving annotated output to: {args.save} ({width}x{height} @ {eff_fps:.1f}fps)")

    # Per-person rolling buffers and State Machine
    kpts_buffers: dict[int, deque] = {}
    bbox_buffers: dict[int, deque] = {}
    sm = FallStateMachine(fps=eff_fps, prob_thresh=threshold)

    frame_idx = 0
    processed_frames = 0
    alert_events = 0
    prev_alert_ids: set[int] = set()
    t0_wall = time.time()

    print(f"[Detect] Running inference (threshold={threshold:.2f}, eff_fps={eff_fps:.1f})... Press 'q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if step > 1 and (frame_idx - 1) % step != 0:
                continue
            processed_frames += 1

            results = pose_model.track(
                frame,
                imgsz=args.imgsz,
                conf=0.15,
                persist=True,
                tracker=args.tracker,
                device=yolo_dev,
                verbose=False,
            )

            res = results[0]
            active_ids: set[int] = set()
            any_alert_now = False

            if (
                res.boxes is not None
                and len(res.boxes) > 0
                and res.keypoints is not None
                and res.keypoints.data is not None
            ):
                boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                kpts_all = res.keypoints.data.cpu().numpy().astype(np.float32)
                if res.boxes.id is not None:
                    track_ids = res.boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(1, len(boxes) + 1))

                for tid, bbox, kpts in zip(track_ids, boxes, kpts_all):
                    active_ids.add(tid)
                    if tid not in kpts_buffers:
                        kpts_buffers[tid] = deque(maxlen=window_size)
                        bbox_buffers[tid] = deque(maxlen=window_size)
                    kpts_buffers[tid].append(kpts)
                    bbox_buffers[tid].append(bbox)

                    k_seq = np.stack(list(kpts_buffers[tid]), axis=0)
                    b_seq = np.stack(list(bbox_buffers[tid]), axis=0)
                    feats, metrics = extract_sequence_features(k_seq, b_seq, fps=eff_fps)

                    fall_prob = 0.0
                    if len(k_seq) >= window_size:
                        f_norm = (feats - feat_mean) / feat_std
                        with torch.no_grad():
                            x_t = torch.from_numpy(f_norm[None, :, :]).to(device)
                            fall_prob = float(torch.sigmoid(clf(x_t)).item())

                    st = sm.update(
                        track_id=tid,
                        fall_prob=fall_prob,
                        torso_angle=float(metrics["torso_angle"][-1]),
                        aspect_ratio=float(metrics["aspect_ratio"][-1]),
                        motion_energy=float(metrics["motion_energy"][-1]),
                        d_head_hip=float(metrics["d_head_hip"][-1]),
                    )

                    if st.status in ("FALL_ALERT", "SLOW_SLUMP_ALERT"):
                        any_alert_now = True
                        if tid not in prev_alert_ids:
                            alert_events += 1
                            prev_alert_ids.add(tid)
                            print(
                                f"  [ALERT #{alert_events}] frame={frame_idx} | ID={tid} | "
                                f"status={st.status} | prob={fall_prob:.2f} | angle={metrics['torso_angle'][-1]:.1f}deg"
                            )
                    else:
                        prev_alert_ids.discard(tid)

                    # Draw person bbox, skeleton, and telemetry
                    color = STATUS_COLORS.get(st.status, (255, 255, 255))
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if "ALERT" in st.status else 2)
                    draw_skeleton(frame, kpts, color)

                    label = f"ID:{tid} {st.status} p={fall_prob:.2f} ang={metrics['torso_angle'][-1]:.0f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    y_txt = max(y1 - 8, th + 6)
                    cv2.rectangle(frame, (x1, y_txt - th - 6), (x1 + tw + 6, y_txt + 4), color, -1)
                    cv2.putText(frame, label, (x1 + 3, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            # Tick tracks that disappeared right after entering POTENTIAL_FALL (e.g. fell flat/occluded)
            escalated = sm.update_missing(active_ids)
            for tid, st in escalated:
                any_alert_now = True
                if tid not in prev_alert_ids:
                    alert_events += 1
                    prev_alert_ids.add(tid)
                    print(
                        f"  [ALERT #{alert_events}] frame={frame_idx} | ID={tid} | "
                        f"status={st.status} (post-fall occluded) | last_prob={st.last_prob:.2f}"
                    )

            # Cleanup stale buffers occasionally
            if processed_frames % 90 == 0:
                sm.cleanup_inactive(active_ids)
                for tid in list(kpts_buffers.keys()):
                    if tid not in active_ids:
                        del kpts_buffers[tid]
                        del bbox_buffers[tid]

            # Top status banner
            elapsed = max(time.time() - t0_wall, 1e-3)
            run_fps = processed_frames / elapsed
            banner_color = (0, 0, 220) if any_alert_now else (40, 40, 40)
            banner_text = (
                f"FALL / ACCIDENT DETECTED!  |  Alerts: {alert_events}  |  FPS: {run_fps:.1f}"
                if any_alert_now
                else f"Monitoring (Normal)  |  Persons: {len(active_ids)}  |  Alerts: {alert_events}  |  FPS: {run_fps:.1f}"
            )
            cv2.rectangle(frame, (0, 0), (width, 36), banner_color, -1)
            cv2.putText(frame, banner_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if writer is not None:
                writer.write(frame)

            if not args.no_show:
                cv2.imshow("Fall & Accident Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    print(f"[Detect] Finished. Processed {processed_frames} frames | Total alert events: {alert_events}")


if __name__ == "__main__":
    main()
