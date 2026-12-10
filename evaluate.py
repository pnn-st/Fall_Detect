"""
Step 3: Evaluate trained Fall Detection model on held-out validation groups.
Reports:
  1. Window-level Confusion Matrix, Precision, Recall, F1, ROC-AUC, PR-AUC
  2. Event/Video-level Fall Detection Rate & False Alarm Rate on ADL videos
Saves report to eval_results/evaluation_report.txt.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from config import (
    BEST_MODEL_PATH,
    EVAL_DIR,
    KEYPOINTS_CACHE_FILE,
    METADATA_CSV_FILE,
    VAL_STRIDE,
    WINDOW_SIZE,
)
from features import extract_sequence_features
from model import build_model
from state_machine import FallStateMachine
from train import FallWindowDataset, build_window_index, predict_probs


@torch.no_grad()
def evaluate_event_level(
    model: torch.nn.Module,
    kpts_all: np.ndarray,
    bboxes_all: np.ndarray,
    offsets: np.ndarray,
    meta_df: pd.DataFrame,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    threshold: float,
    window_size: int,
    device: torch.device,
) -> tuple[list[str], dict]:
    """Run sliding window + Layer-2 State Machine video by video to measure real event-level accuracy."""
    model.eval()
    lines = []
    tp_vid = fn_vid = tn_vid = fp_vid = 0

    for _, row in meta_df.iterrows():
        v_idx = int(row["video_idx"])
        s0, s1 = int(offsets[v_idx]), int(offsets[v_idx + 1])
        T = s1 - s0
        if T < window_size:
            continue

        k = kpts_all[s0:s1]
        b = bboxes_all[s0:s1]
        fps = float(row["fps"])
        is_fall_vid = bool(row["is_fall_video"])

        feats, metrics = extract_sequence_features(k, b, fps=fps)
        feats_norm = (feats - feat_mean) / feat_std

        # Batch-predict all sliding windows (stride=1) for smooth frame-by-frame State Machine test
        win_batch = np.stack(
            [feats_norm[t - window_size + 1 : t + 1] for t in range(window_size - 1, T)],
            axis=0,
        )
        probs = torch.sigmoid(model(torch.from_numpy(win_batch).to(device))).cpu().numpy()

        sm = FallStateMachine(fps=fps, prob_thresh=threshold)
        triggered_alert = False
        max_prob = float(np.max(probs))
        peak_status = "NORMAL"

        for idx_p, t in enumerate(range(window_size - 1, T)):
            st = sm.update(
                track_id=1,
                fall_prob=float(probs[idx_p]),
                torso_angle=float(metrics["torso_angle"][t]),
                aspect_ratio=float(metrics["aspect_ratio"][t]),
                motion_energy=float(metrics["motion_energy"][t]),
                d_head_hip=float(metrics["d_head_hip"][t]),
            )
            if st.status in ("FALL_ALERT", "SLOW_SLUMP_ALERT", "FALL_RECOVERED"):
                triggered_alert = True
                peak_status = st.status

        if is_fall_vid:
            if triggered_alert:
                tp_vid += 1
                verdict = "PASS (Detected)"
            else:
                fn_vid += 1
                verdict = "MISS (False Neg)"
        else:
            if triggered_alert:
                fp_vid += 1
                verdict = "FALSE ALARM"
            else:
                tn_vid += 1
                verdict = "PASS (Normal)"

        lines.append(
            f"  {row['source']:8s} | {row['video_name']:24s} | true={'FALL' if is_fall_vid else 'ADL ':4s} | "
            f"max_p={max_prob:.3f} | state={peak_status:16s} | {verdict}"
        )

    summary = {
        "tp_vid": tp_vid,
        "fn_vid": fn_vid,
        "tn_vid": tn_vid,
        "fp_vid": fp_vid,
        "event_recall": tp_vid / max(tp_vid + fn_vid, 1),
        "event_far": fp_vid / max(tn_vid + fp_vid, 1),
    }
    return lines, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Fall Detection model")
    parser.add_argument("--model-path", type=str, default=str(BEST_MODEL_PATH), help="Path to checkpoint")
    parser.add_argument("--threshold", type=float, default=-1.0, help="Override decision threshold (default: checkpoint's best_threshold)")
    parser.add_argument("--all", action="store_true", help="Evaluate on all videos instead of held-out validation groups only")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)

    model = build_model(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        arch=str(ckpt["arch"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    feat_mean = ckpt["feat_mean"]
    feat_std = ckpt["feat_std"]
    window_size = int(ckpt.get("window_size", WINDOW_SIZE))
    threshold = args.threshold if args.threshold > 0 else float(ckpt["best_threshold"])
    val_groups = set(ckpt.get("val_groups", []))

    data = np.load(KEYPOINTS_CACHE_FILE)
    kpts_all = data["kpts"]
    bboxes_all = data["bboxes"]
    labels_all = data["labels"]
    offsets = data["offsets"]
    meta_df = pd.read_csv(METADATA_CSV_FILE)

    if not args.all and val_groups:
        eval_meta = meta_df[meta_df["group_id"].isin(val_groups)].copy()
        split_name = f"HELD-OUT VALIDATION ({len(val_groups)} groups, {len(eval_meta)} videos)"
    else:
        eval_meta = meta_df.copy()
        split_name = f"ALL VIDEOS ({len(eval_meta)} videos)"

    windows = build_window_index(
        labels_all, offsets, eval_meta, window_size=window_size, stride=VAL_STRIDE, bboxes=bboxes_all
    )
    ds = FallWindowDataset(kpts_all, bboxes_all, windows, feat_mean=feat_mean, feat_std=feat_std, augment=False)
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    probs, targets = predict_probs(model, loader, device)
    preds = (probs >= threshold).astype(int)

    cm = confusion_matrix(targets, preds, labels=[0, 1])
    prec = precision_score(targets, preds, zero_division=0)
    rec = recall_score(targets, preds, zero_division=0)
    f1 = f1_score(targets, preds, zero_division=0)
    roc = roc_auc_score(targets, probs) if len(np.unique(targets)) > 1 else 0.0
    pr = average_precision_score(targets, probs) if len(np.unique(targets)) > 1 else 0.0

    event_lines, ev_sum = evaluate_event_level(
        model, kpts_all, bboxes_all, offsets, eval_meta, feat_mean, feat_std, threshold, window_size, device
    )

    report_lines = [
        "=" * 78,
        f"FALL DETECTION EVALUATION REPORT — {split_name}",
        f"Checkpoint: {args.model_path} | Arch: {ckpt['arch']} | Threshold: {threshold:.2f}",
        "=" * 78,
        "",
        "[1] Window-Level Metrics:",
        f"  Total Windows : {len(targets)} (Normal={int(np.sum(targets == 0))}, Fall={int(np.sum(targets == 1))})",
        f"  Precision     : {prec:.4f}",
        f"  Recall        : {rec:.4f}",
        f"  F1-Score      : {f1:.4f}",
        f"  ROC-AUC       : {roc:.4f}",
        f"  PR-AUC        : {pr:.4f}",
        "  Confusion Matrix (rows=True [Normal, Fall], cols=Pred [Normal, Fall]):",
        f"    [[{cm[0, 0]:5d}, {cm[0, 1]:5d}],",
        f"     [{cm[1, 0]:5d}, {cm[1, 1]:5d}]]",
        "",
        classification_report(targets, preds, target_names=["Normal", "Fall"], zero_division=0),
        "[2] Event / Video-Level Metrics (Sequence Model + Layer-2 State Machine):",
        f"  Fall Videos Detected : {ev_sum['tp_vid']} / {ev_sum['tp_vid'] + ev_sum['fn_vid']} "
        f"(Event Recall = {ev_sum['event_recall']*100:.1f}%)",
        f"  ADL Videos Clean     : {ev_sum['tn_vid']} / {ev_sum['tn_vid'] + ev_sum['fp_vid']} "
        f"(False Alarm Rate = {ev_sum['event_far']*100:.1f}%)",
        "",
        "Per-Video Breakdown:",
        *event_lines,
    ]
    report_text = "\n".join(report_lines)
    print(report_text)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    report_path = EVAL_DIR / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\n[Eval] Report saved to: {report_path}")


if __name__ == "__main__":
    main()
