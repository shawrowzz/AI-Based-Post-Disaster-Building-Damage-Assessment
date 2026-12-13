"""
Central configuration loader.
Reads settings from environment variables (.env file) with CLI argument overrides.
"""
import os
import argparse
from pathlib import Path

# Attempt to load .env file if python-dotenv is installed
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
except ImportError:
    # Minimal fallback parser if dotenv is not yet installed
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'").strip('"')
                    if k not in os.environ:
                        os.environ[k] = v


def get_env_list(key, default, cast_type=str):
    val = os.getenv(key)
    if not val:
        return default
    return [cast_type(x.strip()) for x in val.split(",") if x.strip()]


class Config:
    def __init__(self, cli_args=None):
        # 1. Dataset paths from environment
        self.train_dir = os.getenv("XBD_TRAIN_DIR", "./data/train")
        self.val_dir = os.getenv("XBD_VAL_DIR", "./data/hold")
        self.test_dir = os.getenv("XBD_TEST_DIR", "./data/test")

        # 2. Output and logging paths
        explicit_ckpt = os.getenv("CHECKPOINT_DIR")
        explicit_log = os.getenv("LOG_DIR")
        self.output_dir = os.getenv("OUTPUT_DIR", "./outputs")

        # 3. Hardware and performance
        self.device = os.getenv("DEVICE", "").strip() or None
        self.use_amp = os.getenv("USE_AMP", "true").lower() in ("true", "1", "yes")
        self.num_workers = int(os.getenv("NUM_WORKERS", "4"))

        # 4. Training hyperparameters
        self.batch_size = int(os.getenv("BATCH_SIZE", "8"))
        self.epochs = int(os.getenv("EPOCHS", "30"))
        self.lr = float(os.getenv("LEARNING_RATE", "0.00015"))
        self.weight_decay = float(os.getenv("WEIGHT_DECAY", "0.0001"))
        self.crop_size = int(os.getenv("CROP_SIZE", "512"))
        self.seed = int(os.getenv("SEED", "42"))

        # 5. Class weighting & benchmark models
        self.class_weights = get_env_list("CLASS_WEIGHTS", [0.2, 1.0, 2.0, 2.0, 2.0], cast_type=float)
        assert len(self.class_weights) == 5, f"CLASS_WEIGHTS must have 5 values, got {len(self.class_weights)}"
        self.backbones = get_env_list("BENCHMARK_BACKBONES", [
            "resnet50.a1_in1k",
            "convnext_tiny.fb_in1k",
            "swin_tiny_patch4_window7_224"
        ])
        self.gradcam_tiles = int(os.getenv("GRADCAM_TILES", "20"))

        # Override with any CLI arguments provided
        if cli_args:
            for k, v in vars(cli_args).items():
                if v is not None and hasattr(self, k):
                    setattr(self, k, v)

        # Derive subdirectories from the final output_dir unless explicitly set (Fixes H1)
        cli_ckpt = getattr(cli_args, 'checkpoint_dir', None) if cli_args else None
        cli_log = getattr(cli_args, 'log_dir', None) if cli_args else None
        self.checkpoint_dir = cli_ckpt or explicit_ckpt or os.path.join(self.output_dir, "checkpoints")
        self.log_dir = cli_log or explicit_log or os.path.join(self.output_dir, "logs")

        # Ensure directories exist
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Helper to attach environment-overriding flags to any script CLI."""
    parser.add_argument("--train-dir", type=str, default=None, help="Path to training data (images/ and targets/)")
    parser.add_argument("--val-dir", type=str, default=None, help="Path to validation data (images/ and targets/)")
    parser.add_argument("--test-dir", type=str, default=None, help="Path to official held-out test data")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Checkpoint directory")
    parser.add_argument("--log-dir", type=str, default=None, help="Log directory")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('cuda', 'mps', 'cpu')")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=None, help="Total training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--crop-size", type=int, default=None, help="Image crop dimension (e.g. 512)")
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable automatic mixed precision")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    return parser
