"""Central configuration constants and artifact paths for AlphaVision."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

DEFAULT_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "alphavision_cnn.pt"
DEFAULT_CALIBRATION_PATH: Path = ARTIFACTS_DIR / "calibration.json"
DEFAULT_TRAINING_HISTORY_PATH: Path = ARTIFACTS_DIR / "training_history.json"
DEFAULT_EVALUATION_REPORT_PATH: Path = ARTIFACTS_DIR / "evaluation_report.json"

NUM_CLASSES: int = 26
LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LETTER_TO_INDEX: dict[str, int] = {letter: idx for idx, letter in enumerate(LETTERS)}
INDEX_TO_LETTER: dict[int, str] = {idx: letter for idx, letter in enumerate(LETTERS)}

IMAGE_SIZE: int = 28
CANVAS_BOX_SIZE: int = 24

DEFAULT_SEED: int = 42
VAL_FRACTION: float = 0.10


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for model training and validation splitting."""

    epochs: int = 14
    batch_size: int = 512
    max_lr: float = 3.0e-3
    weight_decay: float = 1e-4
    val_fraction: float = VAL_FRACTION
    seed: int = DEFAULT_SEED
    num_workers: int = 0
    base_channels: int = 24
    dropout: float = 0.25
    num_threads: int = 8


def ensure_project_dirs() -> None:
    """Ensure required data and artifact directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
