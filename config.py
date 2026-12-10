"""
Configuration for Elderly Fall & Accident Detection System
(Nursing Home Hallways & Gardens)
"""
from pathlib import Path

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent
DATASET_VIDEOS_DIR = BASE_DIR / "dataset_videos"
DATASET_MONTREAL_DIR = BASE_DIR / "dataset_montreal"
DATASET_CUSTOM_DIR = BASE_DIR / "dataset_custom"  # Optional: user's own clips

CACHE_DIR = BASE_DIR / "data_cache"
KEYPOINTS_CACHE_FILE = CACHE_DIR / "keypoints_dataset.npz"
METADATA_CSV_FILE = CACHE_DIR / "videos_metadata.csv"

MODELS_DIR = BASE_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_fall_model.pt"
EVAL_DIR = BASE_DIR / "eval_results"

# === Video & Sliding Window Settings ===
TARGET_FPS = 30.0
WINDOW_SIZE = 30          # 30 frames = 1.0 sec at 30 FPS
TRAIN_STRIDE = 5          # Slide every 5 frames during training
VAL_STRIDE = 5
FALL_MIN_FRAMES = 10      # Window is labeled Fall if >= 10 frames (or last-10 rule) are Fall
LAST_K_FRAMES = 10        # Check last 10 frames rule for transition windows

# === Pose Estimation Settings ===
DEFAULT_POSE_MODEL = "yolo11s-pose.pt"  # Use yolo11m-pose.pt --imgsz 960 for far-field CCTV
DEFAULT_IMGSZ = 640
KEYPOINT_CONF_THRESH = 0.25
INTERP_MAX_GAP = 5        # Max consecutive missing frames to linearly interpolate

# === Feature & Model Settings ===
NUM_KEYPOINTS = 17
FEATURE_DIM = 55          # Matches features.py output dimension

# COCO 17 keypoint left-right pairs for Horizontal Flip augmentation
COCO_FLIP_PAIRS = [
    (1, 2),   # eyes
    (3, 4),   # ears
    (5, 6),   # shoulders
    (7, 8),   # elbows
    (9, 10),  # wrists
    (11, 12), # hips
    (13, 14), # knees
    (15, 16), # ankles
]

# === Training Hyperparameters ===
RANDOM_SEED = 42
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 12
NUM_FOLDS = 5             # StratifiedGroupKFold (uses 1 fold as val = ~20%)

# === State Machine Thresholds (Inference) ===
FALL_PROB_THRESH = 0.55         # Default probability threshold (overridden by saved best_thresh)
FALL_CONFIRM_FRAMES = 3         # Consecutive high-prob predictions to trigger potential fall
POST_FALL_WAIT_SEC = 0.5        # Seconds staying low/lying after fall impact -> FALL ALERT
SLOW_SLUMP_SEC = 6.0            # Seconds of low motion on ground -> SLOW SLUMP ALERT
STILL_MOTION_THRESH = 0.035     # Normalized motion energy threshold for "still"
HORIZONTAL_ANGLE_THRESH = 58.0  # Degrees from vertical considered lying/slumped
ASPECT_RATIO_LYING = 0.95       # BBox width/height ratio considered lying
UPRIGHT_ANGLE_THRESH = 38.0     # Degrees from vertical considered back upright (recovered)
