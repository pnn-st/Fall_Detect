"""
Step 2: Train Fall & Accident Detection Sequence Model (Binary: Normal vs Fall/Accident).
Features:
  - Sliding window (30 frames) with last-10-frames transition labeling rule
  - StratifiedGroupKFold split (guarantees all 8 Montreal cameras of a chute stay in same split)
  - Online raw-keypoint Data Augmentation (Horizontal Flip, Speed, Keypoint Dropout, Jitter)
  - Weighted BCEWithLogitsLoss + AdamW + CosineAnnealingLR + Early Stopping
  - Automatic optimal threshold selection on validation set
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    FALL_MIN_FRAMES,
    FEATURE_DIM,
    KEYPOINTS_CACHE_FILE,
    LAST_K_FRAMES,
    LEARNING_RATE,
    METADATA_CSV_FILE,
    MODELS_DIR,
    NUM_FOLDS,
    RANDOM_SEED,
    TARGET_FPS,
    TRAIN_STRIDE,
    VAL_STRIDE,
    WEIGHT_DECAY,
    WINDOW_SIZE,
)
from features import augment_raw_window, extract_sequence_features
from model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def label_window(win_labels: np.ndarray) -> int:
    """
    Apply sliding window labeling rule:
      - Label = 1 (Fall) if >= FALL_MIN_FRAMES (10) frames in window are Fall,
        OR >= half of the last 10 frames are Fall (early alert on transition Normal -> Fall).
      - Label = 0 (Normal) if 0 Fall frames and majority of frames are Normal (not post-fall lying).
      - Label = -1 (Skip) for pure post-fall lying windows (handled by State Machine).
    """
    n_fall = int(np.sum(win_labels == 1))
    last_k = win_labels[-LAST_K_FRAMES:]
    n_fall_last_k = int(np.sum(last_k == 1))
    n_post = int(np.sum(win_labels == -1))

    if n_fall >= FALL_MIN_FRAMES or n_fall_last_k >= (LAST_K_FRAMES // 2):
        return 1
    if n_fall == 0 and n_post < (len(win_labels) // 3):
        return 0
    return -1


def build_window_index(
    labels: np.ndarray,
    offsets: np.ndarray,
    meta_df: pd.DataFrame,
    window_size: int,
    stride: int,
    bboxes: np.ndarray | None = None,
    min_detect_ratio: float = 0.5,
) -> list[dict]:
    """Create list of valid sliding window descriptors across all videos (skipping empty-room windows)."""
    windows: list[dict] = []
    for _, row in meta_df.iterrows():
        v_idx = int(row["video_idx"])
        s0 = int(offsets[v_idx])
        s1 = int(offsets[v_idx + 1])
        T = s1 - s0
        if T < window_size:
            continue

        v_labels = labels[s0:s1]
        v_bboxes = bboxes[s0:s1] if bboxes is not None else None
        fps = float(row["fps"])
        width = float(row["frame_width"])
        group_id = str(row["group_id"])
        video_id = str(row["video_id"])

        for start in range(0, T - window_size + 1, stride):
            if v_bboxes is not None:
                wb = v_bboxes[start : start + window_size]
                det_ratio = float(np.mean((wb[:, 2] - wb[:, 0]) > 1.0))
                if det_ratio < min_detect_ratio:
                    continue
            w_lbl = label_window(v_labels[start : start + window_size])
            if w_lbl == -1:
                continue
            windows.append(
                {
                    "global_start": s0 + start,
                    "global_end": s0 + start + window_size,
                    "label": w_lbl,
                    "group_id": group_id,
                    "video_id": video_id,
                    "fps": fps,
                    "frame_width": width,
                }
            )
    return windows


class FallWindowDataset(Dataset):
    """Dataset returning standardized (T, F) features and binary label."""

    def __init__(
        self,
        kpts_all: np.ndarray,
        bboxes_all: np.ndarray,
        windows: list[dict],
        feat_mean: np.ndarray | None = None,
        feat_std: np.ndarray | None = None,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ):
        self.kpts_all = kpts_all
        self.bboxes_all = bboxes_all
        self.windows = windows
        self.feat_mean = feat_mean
        self.feat_std = feat_std
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        # Precompute clean features when not augmenting (makes validation super fast)
        self.cached_feats: list[np.ndarray] | None = None
        if not augment:
            self.cached_feats = []
            for w in windows:
                k = kpts_all[w["global_start"] : w["global_end"]]
                b = bboxes_all[w["global_start"] : w["global_end"]]
                f, _ = extract_sequence_features(k, b, fps=w["fps"])
                if feat_mean is not None and feat_std is not None:
                    f = (f - feat_mean) / feat_std
                self.cached_feats.append(f.astype(np.float32))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.windows[idx]
        if self.cached_feats is not None:
            feat = self.cached_feats[idx]
        else:
            k = self.kpts_all[w["global_start"] : w["global_end"]]
            b = self.bboxes_all[w["global_start"] : w["global_end"]]
            if self.augment:
                k, b = augment_raw_window(k, b, self.rng, frame_width=w["frame_width"])
            feat, _ = extract_sequence_features(k, b, fps=w["fps"])
            if self.feat_mean is not None and self.feat_std is not None:
                feat = (feat - self.feat_mean) / self.feat_std

        return torch.from_numpy(feat.astype(np.float32)), torch.tensor(float(w["label"]), dtype=torch.float32)


def compute_train_stats(
    kpts_all: np.ndarray,
    bboxes_all: np.ndarray,
    train_windows: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std strictly on the training set (no leakage)."""
    feats_list = []
    for w in train_windows:
        k = kpts_all[w["global_start"] : w["global_end"]]
        b = bboxes_all[w["global_start"] : w["global_end"]]
        f, _ = extract_sequence_features(k, b, fps=w["fps"])
        feats_list.append(f)
    stacked = np.concatenate(feats_list, axis=0)  # (N*T, F)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(stacked.std(axis=0), 1e-4).astype(np.float32)
    return mean, std


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, targets_all = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_all.append(probs)
        targets_all.append(y.numpy())
    return np.concatenate(probs_all), np.concatenate(targets_all)


def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.25, 0.80, 56):
        preds = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fall & Accident Detection Model")
    parser.add_argument("--arch", type=str, default="cnn_gru", choices=["cnn_gru", "bilstm", "tcn"], help="Model architecture")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden size")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--fold", type=int, default=0, help="Validation fold index (0..4)")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    parser.add_argument("--save-path", type=str, default=str(BEST_MODEL_PATH), help="Output checkpoint path")
    args = parser.parse_args()

    set_seed(args.seed)

    if not KEYPOINTS_CACHE_FILE.exists() or not METADATA_CSV_FILE.exists():
        raise SystemExit(
            f"Keypoints cache not found at {KEYPOINTS_CACHE_FILE}.\n"
            "Please run `python extract_keypoints.py` first!"
        )

    data = np.load(KEYPOINTS_CACHE_FILE)
    kpts_all = data["kpts"]
    bboxes_all = data["bboxes"]
    labels_all = data["labels"]
    offsets = data["offsets"]
    meta_df = pd.read_csv(METADATA_CSV_FILE)

    print(f"[Train] Loaded {len(meta_df)} videos ({len(kpts_all)} total frames).")

    # Build sliding windows (skip empty-room windows with <50% person presence)
    all_windows = build_window_index(
        labels=labels_all,
        offsets=offsets,
        meta_df=meta_df,
        window_size=WINDOW_SIZE,
        stride=TRAIN_STRIDE,
        bboxes=bboxes_all,
    )
    y_all = np.array([w["label"] for w in all_windows], dtype=np.int64)
    groups_all = np.array([w["group_id"] for w in all_windows])

    n_normal = int(np.sum(y_all == 0))
    n_fall = int(np.sum(y_all == 1))
    print(f"[Train] Sliding windows (W={WINDOW_SIZE}, stride={TRAIN_STRIDE}): total={len(all_windows)} | Normal={n_normal}, Fall={n_fall}")

    # Group-wise stratified split (no camera/scene leakage!)
    sgkf = StratifiedGroupKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=args.seed)
    splits = list(sgkf.split(np.zeros(len(y_all)), y_all, groups_all))
    train_idx, val_idx = splits[args.fold % NUM_FOLDS]

    train_windows = [all_windows[i] for i in train_idx]
    val_windows = [all_windows[i] for i in val_idx]
    train_groups = sorted(set(w["group_id"] for w in train_windows))
    val_groups = sorted(set(w["group_id"] for w in val_windows))

    assert len(set(train_groups) & set(val_groups)) == 0, "Data leakage detected between train and val groups!"

    tr_fall = sum(w["label"] == 1 for w in train_windows)
    tr_norm = sum(w["label"] == 0 for w in train_windows)
    va_fall = sum(w["label"] == 1 for w in val_windows)
    va_norm = sum(w["label"] == 0 for w in val_windows)

    print(f"[Train] Group Split (fold {args.fold}/{NUM_FOLDS}):")
    print(f"  Train: {len(train_windows)} windows (Normal={tr_norm}, Fall={tr_fall}) across {len(train_groups)} groups")
    print(f"  Val  : {len(val_windows)} windows (Normal={va_norm}, Fall={va_fall}) across {len(val_groups)} groups")

    # Compute standardization stats on train set only
    feat_mean, feat_std = compute_train_stats(kpts_all, bboxes_all, train_windows)

    train_ds = FallWindowDataset(
        kpts_all, bboxes_all, train_windows, feat_mean=feat_mean, feat_std=feat_std, augment=True, seed=args.seed
    )
    val_ds = FallWindowDataset(
        kpts_all, bboxes_all, val_windows, feat_mean=feat_mean, feat_std=feat_std, augment=False, seed=args.seed
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(input_dim=FEATURE_DIM, hidden_dim=args.hidden_dim, arch=args.arch).to(device)

    pos_weight_val = float(np.clip(tr_norm / max(tr_fall, 1), 1.0, 8.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    print(f"[Train] Model={args.arch} (hidden={args.hidden_dim}) on {device} | pos_weight={pos_weight_val:.2f}")
    print("-" * 86)

    best_score = -1.0
    best_state = None
    best_metrics: dict = {}
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item()) * len(y)
            n_samples += len(y)

        scheduler.step()
        train_loss = total_loss / max(n_samples, 1)

        val_probs, val_targets = predict_probs(model, val_loader, device)
        val_thresh, val_f1 = find_best_threshold(val_targets, val_probs)
        val_preds = (val_probs >= val_thresh).astype(int)
        val_prec = precision_score(val_targets, val_preds, zero_division=0)
        val_rec = recall_score(val_targets, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_targets, val_probs) if len(np.unique(val_targets)) > 1 else 0.0
        val_ap = average_precision_score(val_targets, val_probs) if len(np.unique(val_targets)) > 1 else 0.0

        # Combined selection metric: F1 + PR-AUC
        score = 0.6 * val_f1 + 0.4 * val_ap
        improved = ""
        if score > best_score:
            best_score = score
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "epoch": epoch,
                "val_f1": float(val_f1),
                "val_precision": float(val_prec),
                "val_recall": float(val_rec),
                "val_roc_auc": float(val_auc),
                "val_pr_auc": float(val_ap),
                "best_threshold": float(val_thresh),
            }
            improved = " *BEST*"
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
            f"F1={val_f1:.4f} (P={val_prec:.3f} R={val_rec:.3f}) | "
            f"ROC={val_auc:.4f} PR={val_ap:.4f} | thr={val_thresh:.2f}{improved}"
        )

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"[Train] Early stopping triggered after {EARLY_STOP_PATIENCE} epochs without improvement.")
            break

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = args.save_path
    checkpoint = {
        "model_state_dict": best_state,
        "arch": args.arch,
        "input_dim": FEATURE_DIM,
        "hidden_dim": args.hidden_dim,
        "window_size": WINDOW_SIZE,
        "target_fps": TARGET_FPS,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "best_threshold": best_metrics["best_threshold"],
        "val_groups": val_groups,
        "train_groups": train_groups,
        "metrics": best_metrics,
    }
    torch.save(checkpoint, save_path)

    print("-" * 86)
    print(f"[Train] Training complete! Best checkpoint saved to: {save_path}")
    print(
        f"  Best Epoch={best_metrics['epoch']} | Val F1={best_metrics['val_f1']:.4f} | "
        f"Precision={best_metrics['val_precision']:.4f} | Recall={best_metrics['val_recall']:.4f} | "
        f"ROC-AUC={best_metrics['val_roc_auc']:.4f} | Threshold={best_metrics['best_threshold']:.2f}"
    )


if __name__ == "__main__":
    main()
