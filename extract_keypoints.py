"""
Step 1: Extract Pose Keypoints (17 joints) & Bounding Boxes from dataset videos.
Supports:
  - dataset_montreal/ (with annotations.csv, auto downsampled from 120 FPS -> 30 FPS)
  - dataset_videos/   (UR Fall: adl-*.mp4 and fall-*.mp4, optional annotations.csv)
  - dataset_custom/   (Optional: normal/*.mp4, fall/*.mp4, or annotations.csv)

Saves packed arrays to data_cache/keypoints_dataset.npz and summary to data_cache/videos_metadata.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from config import (
    CACHE_DIR,
    DATASET_CUSTOM_DIR,
    DATASET_MONTREAL_DIR,
    DATASET_VIDEOS_DIR,
    DEFAULT_IMGSZ,
    DEFAULT_POSE_MODEL,
    KEYPOINTS_CACHE_FILE,
    METADATA_CSV_FILE,
    TARGET_FPS,
)
from features import auto_localize_fall_interval

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def load_annotations_csv(csv_path: Path) -> dict[str, tuple[int, int, str]]:
    """Load video_name -> (start_fall, end_fall, notes) mapping from CSV."""
    mapping: dict[str, tuple[int, int, str]] = {}
    if not csv_path.exists():
        return mapping
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        vname = str(row["video_name"]).strip()
        start_f = int(row["start_fall"])
        end_f = int(row["end_fall"])
        notes = str(row.get("notes", "")).strip()
        mapping[vname] = (start_f, end_f, notes)
    return mapping


def select_primary_person(result, prev_center: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Pick the main person in a YOLO-Pose result frame.
    Prefers continuity with prev_center when multiple detections exist; otherwise picks largest*conf.
    Returns (kpts (17, 3), bbox (4,), new_center (2,) or None).
    """
    if (
        result.boxes is None
        or len(result.boxes) == 0
        or result.keypoints is None
        or result.keypoints.data is None
        or len(result.keypoints.data) == 0
    ):
        return np.zeros((17, 3), dtype=np.float32), np.zeros((4,), dtype=np.float32), prev_center

    boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
    confs = result.boxes.conf.cpu().numpy().astype(np.float32)
    kpts_all = result.keypoints.data.cpu().numpy().astype(np.float32)

    n = min(len(boxes), len(kpts_all))
    if n == 1:
        b = boxes[0]
        c = np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])], dtype=np.float32)
        return kpts_all[0], b, c

    best_idx = 0
    best_score = -1e18
    for i in range(n):
        b = boxes[i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
        center = np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])], dtype=np.float32)
        score = float(confs[i]) * np.sqrt(area)
        if prev_center is not None:
            dist = float(np.linalg.norm(center - prev_center))
            score -= 0.35 * dist
        if score > best_score:
            best_score = score
            best_idx = i

    b = boxes[best_idx]
    c = np.array([0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])], dtype=np.float32)
    return kpts_all[best_idx], b, c


def extract_video_keypoints(
    video_path: Path,
    pose_model: YOLO,
    device: str,
    imgsz: int,
    batch_size: int = 32,
    target_fps: float = TARGET_FPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """
    Read video downsampled to target_fps, run batched YOLO-Pose, and return:
      - kpts_seq: (T, 17, 3) float32
      - bbox_seq: (T, 4) float32
      - orig_indices: (T,) int32 original frame numbers
      - effective_fps: float
      - frame_width: int
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 1.0 or np.isnan(orig_fps):
        orig_fps = target_fps
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640

    step = max(1, int(round(orig_fps / target_fps)))
    eff_fps = orig_fps / step

    frames_buf: list[np.ndarray] = []
    orig_indices: list[int] = []
    kpts_list: list[np.ndarray] = []
    bbox_list: list[np.ndarray] = []
    prev_center: np.ndarray | None = None

    def _flush_batch() -> None:
        nonlocal prev_center
        if not frames_buf:
            return
        results = pose_model.predict(
            frames_buf,
            imgsz=imgsz,
            conf=0.25,
            device=device,
            verbose=False,
        )
        for res in results:
            k, b, prev_center = select_primary_person(res, prev_center)
            kpts_list.append(k)
            bbox_list.append(b)
        frames_buf.clear()

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            frames_buf.append(frame)
            orig_indices.append(frame_idx)
            if len(frames_buf) >= batch_size:
                _flush_batch()
        frame_idx += 1

    _flush_batch()
    cap.release()

    if not kpts_list:
        return (
            np.zeros((0, 17, 3), dtype=np.float32),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            float(eff_fps),
            frame_width,
        )

    return (
        np.stack(kpts_list, axis=0).astype(np.float32),
        np.stack(bbox_list, axis=0).astype(np.float32),
        np.array(orig_indices, dtype=np.int32),
        float(eff_fps),
        frame_width,
    )


def discover_videos(
    include_montreal: bool = True,
    include_urfd: bool = True,
    include_custom: bool = True,
) -> list[dict]:
    """Collect all dataset video entries with source, group_id, and annotation metadata."""
    entries: list[dict] = []

    # 1. Montreal dataset
    if include_montreal and DATASET_MONTREAL_DIR.exists():
        ann = load_annotations_csv(DATASET_MONTREAL_DIR / "annotations.csv")
        for p in sorted(DATASET_MONTREAL_DIR.iterdir()):
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            start_f, end_f, notes = ann.get(p.name, (-1, -1, ""))
            # Group all cameras of the same chute together (e.g., "chute01 cam1" -> "montreal_chute01")
            chute_tag = notes.split()[0] if notes else p.stem
            group_id = f"montreal_{chute_tag}"
            is_fall_video = start_f >= 0 and end_f >= start_f
            entries.append(
                {
                    "path": p,
                    "source": "montreal",
                    "video_id": p.stem,
                    "group_id": group_id,
                    "is_fall_video": is_fall_video,
                    "start_fall_orig": start_f,
                    "end_fall_orig": end_f,
                    "has_manual_ann": p.name in ann,
                }
            )

    # 2. UR Fall dataset (dataset_videos)
    if include_urfd and DATASET_VIDEOS_DIR.exists():
        ann = load_annotations_csv(DATASET_VIDEOS_DIR / "annotations.csv")
        for p in sorted(DATASET_VIDEOS_DIR.iterdir()):
            if p.suffix.lower() not in VIDEO_EXTS:
                continue
            name_lower = p.name.lower()
            if p.name in ann:
                start_f, end_f, _ = ann[p.name]
                is_fall_video = start_f >= 0 and end_f >= start_f
                has_ann = True
            else:
                is_fall_video = name_lower.startswith("fall")
                start_f, end_f = (-1, -1)
                has_ann = False
            entries.append(
                {
                    "path": p,
                    "source": "urfd",
                    "video_id": p.stem,
                    "group_id": f"urfd_{p.stem}",
                    "is_fall_video": is_fall_video,
                    "start_fall_orig": start_f,
                    "end_fall_orig": end_f,
                    "has_manual_ann": has_ann,
                }
            )

    # 3. Optional custom dataset (dataset_custom/normal/*.mp4, dataset_custom/fall/*.mp4, or annotations.csv)
    if include_custom and DATASET_CUSTOM_DIR.exists():
        ann = load_annotations_csv(DATASET_CUSTOM_DIR / "annotations.csv")
        for p in sorted(DATASET_CUSTOM_DIR.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
                continue
            parent_name = p.parent.name.lower()
            if p.name in ann:
                start_f, end_f, _ = ann[p.name]
                is_fall_video = start_f >= 0 and end_f >= start_f
                has_ann = True
            else:
                is_fall_video = ("fall" in parent_name) or p.name.lower().startswith("fall")
                start_f, end_f = (-1, -1)
                has_ann = False
            entries.append(
                {
                    "path": p,
                    "source": "custom",
                    "video_id": f"custom_{p.stem}",
                    "group_id": f"custom_{p.stem}",
                    "is_fall_video": is_fall_video,
                    "start_fall_orig": start_f,
                    "end_fall_orig": end_f,
                    "has_manual_ann": has_ann,
                }
            )

    return entries


def build_frame_labels(
    kpts_seq: np.ndarray,
    bbox_seq: np.ndarray,
    orig_indices: np.ndarray,
    eff_fps: float,
    entry: dict,
) -> tuple[np.ndarray, int, int]:
    """
    Produce frame-level labels for the sampled sequence:
       0 = Normal
       1 = Fall / Accident
      -1 = Post-Fall lying still (ignored in Sequence Model training; handled by State Machine)
    Returns (labels (T,) int8, start_fall_sampled, end_fall_sampled).
    """
    T = len(orig_indices)
    labels = np.zeros(T, dtype=np.int8)

    if not entry["is_fall_video"]:
        return labels, -1, -1

    if entry["has_manual_ann"] and entry["start_fall_orig"] >= 0:
        s_orig = entry["start_fall_orig"]
        e_orig = entry["end_fall_orig"]
        in_fall = (orig_indices >= s_orig) & (orig_indices <= e_orig)
        post_fall = orig_indices > e_orig
        labels[in_fall] = 1
        labels[post_fall] = -1
        fall_pos = np.where(in_fall)[0]
        s_samp = int(fall_pos[0]) if len(fall_pos) > 0 else -1
        e_samp = int(fall_pos[-1]) if len(fall_pos) > 0 else -1
        return labels, s_samp, e_samp

    # Auto-localize fall interval for unannotated fall clips (e.g. URFD fall-*.mp4)
    s_samp, e_samp = auto_localize_fall_interval(kpts_seq, bbox_seq, fps=eff_fps)
    labels[s_samp : e_samp + 1] = 1
    if e_samp + 1 < T:
        labels[e_samp + 1 :] = -1
    return labels, s_samp, e_samp


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract YOLO-Pose keypoints from dataset videos")
    parser.add_argument("--pose-model", type=str, default=DEFAULT_POSE_MODEL, help="YOLO-Pose weights (e.g. yolo11s-pose.pt, yolo11m-pose.pt)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference image size")
    parser.add_argument("--batch-size", type=int, default=32, help="Frames per YOLO inference batch")
    parser.add_argument("--device", type=str, default="auto", help="'auto', '0' (CUDA), or 'cpu'")
    parser.add_argument("--no-montreal", action="store_true", help="Skip dataset_montreal")
    parser.add_argument("--no-urfd", action="store_true", help="Skip dataset_videos")
    args = parser.parse_args()

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"[Extract] Loading pose model '{args.pose_model}' on device={device} (imgsz={args.imgsz})...")
    pose_model = YOLO(args.pose_model)

    entries = discover_videos(
        include_montreal=not args.no_montreal,
        include_urfd=not args.no_urfd,
        include_custom=True,
    )
    if not entries:
        raise SystemExit("No videos found in dataset_videos/, dataset_montreal/, or dataset_custom/.")

    print(f"[Extract] Found {len(entries)} videos to process.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    all_kpts: list[np.ndarray] = []
    all_bboxes: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    offsets = [0]
    meta_rows: list[dict] = []

    for idx, entry in enumerate(entries, start=1):
        vpath: Path = entry["path"]
        kpts, bboxes, orig_idx, eff_fps, width = extract_video_keypoints(
            video_path=vpath,
            pose_model=pose_model,
            device=device,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
        )
        T = len(kpts)
        if T == 0:
            print(f"  [{idx:02d}/{len(entries)}] SKIP (0 frames): {vpath.name}")
            continue

        labels, s_samp, e_samp = build_frame_labels(kpts, bboxes, orig_idx, eff_fps, entry)
        det_rate = float(np.mean((bboxes[:, 2] - bboxes[:, 0]) > 1.0))

        all_kpts.append(kpts)
        all_bboxes.append(bboxes)
        all_labels.append(labels)
        offsets.append(offsets[-1] + T)

        meta_rows.append(
            {
                "video_idx": len(meta_rows),
                "video_id": entry["video_id"],
                "video_name": vpath.name,
                "source": entry["source"],
                "group_id": entry["group_id"],
                "is_fall_video": int(entry["is_fall_video"]),
                "num_frames": T,
                "fps": round(eff_fps, 2),
                "frame_width": width,
                "start_fall_sampled": s_samp,
                "end_fall_sampled": e_samp,
                "n_normal_frames": int(np.sum(labels == 0)),
                "n_fall_frames": int(np.sum(labels == 1)),
                "n_postfall_frames": int(np.sum(labels == -1)),
                "person_detect_rate": round(det_rate, 3),
            }
        )
        print(
            f"  [{idx:02d}/{len(entries)}] {entry['source']:8s} | {vpath.name:24s} | "
            f"T={T:3d} ({eff_fps:4.1f}fps) | det={det_rate*100:5.1f}% | "
            f"fall=[{s_samp:3d}..{e_samp:3d}] | grp={entry['group_id']}"
        )

    packed_kpts = np.concatenate(all_kpts, axis=0)
    packed_bboxes = np.concatenate(all_bboxes, axis=0)
    packed_labels = np.concatenate(all_labels, axis=0)
    offsets_arr = np.array(offsets, dtype=np.int64)

    np.savez_compressed(
        KEYPOINTS_CACHE_FILE,
        kpts=packed_kpts,
        bboxes=packed_bboxes,
        labels=packed_labels,
        offsets=offsets_arr,
    )
    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_csv(METADATA_CSV_FILE, index=False)

    print("\n[Extract] Done!")
    print(f"  Saved keypoints : {KEYPOINTS_CACHE_FILE} (total frames={len(packed_kpts)})")
    print(f"  Saved metadata  : {METADATA_CSV_FILE} (videos={len(meta_df)})")
    print(
        f"  Frame counts    : Normal={int(np.sum(packed_labels == 0))}, "
        f"Fall={int(np.sum(packed_labels == 1))}, Post-Fall(ignored)={int(np.sum(packed_labels == -1))}"
    )


if __name__ == "__main__":
    main()
