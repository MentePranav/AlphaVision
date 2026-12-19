"""Configuration constants, 54-token CTC vocabulary, and paths for AlphaVision 2.0 sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alphavision.config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_SEED
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CAL_PLOT_PATH,
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_CRNN_V22_CURVES_PATH,
    DEFAULT_CRNN_V22_EVAL_PATH,
    DEFAULT_CRNN_V22_HISTORY_PATH,
)

# CTC vocabulary: 0 = <blank>, 1..26 = A..Z, 27..52 = a..z, 53 = space
CTC_BLANK_INDEX: int = 0
CTC_BLANK_TOKEN: str = "<blank>"
SPACE_TOKEN: str = " "

UPPER_LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
LOWER_LETTERS: tuple[str, ...] = tuple("abcdefghijklmnopqrstuvwxyz")
SEQUENCE_CHARS: tuple[str, ...] = UPPER_LETTERS + LOWER_LETTERS + (SPACE_TOKEN,)
CTC_VOCAB: tuple[str, ...] = (CTC_BLANK_TOKEN,) + SEQUENCE_CHARS
SEQ_NUM_CLASSES: int = len(CTC_VOCAB)  # 54

CHAR_TO_CTC_INDEX: dict[str, int] = {
    ch: idx for idx, ch in enumerate(CTC_VOCAB) if idx != CTC_BLANK_INDEX
}
CTC_INDEX_TO_CHAR: dict[int, str] = {
    idx: ch for idx, ch in enumerate(CTC_VOCAB) if idx != CTC_BLANK_INDEX
}

SEQ_IMAGE_HEIGHT: int = 48
SEQ_MIN_WIDTH: int = 64
SEQ_MAX_WIDTH: int = 512
SEQ_CNN_STRIDE: int = 4

SEQ_V21_MAX_WIDTH: int = 640
SEQ_V21_HORIZ_SCALE: float = 1.25


@dataclass(frozen=True)
class SequencePreprocessProfile:
    """Versioned preprocessing geometry & stroke-retention settings (v20 vs v21)."""

    name: str = "v20"
    horiz_scale: float = 1.0
    max_width: int = SEQ_MAX_WIDTH
    dual_threshold: bool = False
    thin_stroke_max_scale: float = 0.45
    suppress_edge_lines: bool = False

    def to_dict(self) -> dict[str, str | float | int | bool]:
        return {
            "name": str(self.name),
            "horiz_scale": float(self.horiz_scale),
            "max_width": int(self.max_width),
            "dual_threshold": bool(self.dual_threshold),
            "thin_stroke_max_scale": float(self.thin_stroke_max_scale),
            "suppress_edge_lines": bool(self.suppress_edge_lines),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> SequencePreprocessProfile:
        if not payload:
            return V20_PREPROCESS_PROFILE
        return cls(
            name=str(payload.get("name", "v20")),
            horiz_scale=float(payload.get("horiz_scale", 1.0)),  # type: ignore[arg-type]
            max_width=int(payload.get("max_width", SEQ_MAX_WIDTH)),  # type: ignore[arg-type]
            dual_threshold=bool(payload.get("dual_threshold", False)),
            thin_stroke_max_scale=float(payload.get("thin_stroke_max_scale", 0.45)),  # type: ignore[arg-type]
            suppress_edge_lines=bool(payload.get("suppress_edge_lines", False)),
        )


V20_PREPROCESS_PROFILE = SequencePreprocessProfile(
    name="v20",
    horiz_scale=1.0,
    max_width=SEQ_MAX_WIDTH,
    dual_threshold=False,
    thin_stroke_max_scale=0.45,
    suppress_edge_lines=False,
)

V21_PREPROCESS_PROFILE = SequencePreprocessProfile(
    name="v21",
    horiz_scale=SEQ_V21_HORIZ_SCALE,
    max_width=SEQ_V21_MAX_WIDTH,
    dual_threshold=True,
    thin_stroke_max_scale=1.0,
    suppress_edge_lines=True,
)


def get_preprocess_profile(name: str = "v20") -> SequencePreprocessProfile:
    """Look up a versioned preprocessing profile by name ('v20' or 'v21')."""
    if name == "v20":
        return V20_PREPROCESS_PROFILE
    if name == "v21":
        return V21_PREPROCESS_PROFILE
    raise ValueError(f"Unknown sequence preprocess profile {name!r}; expected 'v20' or 'v21'.")


SEQ_DATA_DIR: Path = DATA_DIR / "sequences"
SEQ_V21_DATA_DIR: Path = DATA_DIR / "sequences_v21"
DEFAULT_CRNN_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "alphavision_crnn.pt"
DEFAULT_CRNN_CALIBRATION_PATH: Path = ARTIFACTS_DIR / "crnn_calibration.json"
DEFAULT_CRNN_HISTORY_PATH: Path = ARTIFACTS_DIR / "crnn_training_history.json"
DEFAULT_CRNN_EVAL_PATH: Path = ARTIFACTS_DIR / "crnn_evaluation_report.json"
DEFAULT_CRNN_CURVES_ASSET_PATH: Path = ARTIFACTS_DIR / "crnn_training_curves.png"
DEFAULT_CRNN_CAL_PLOT_ASSET_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_reliability.png"

DEFAULT_CRNN_V21_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "alphavision_crnn_v21.pt"
DEFAULT_CRNN_V21_CALIBRATION_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_v21.json"
DEFAULT_CRNN_V21_HISTORY_PATH: Path = ARTIFACTS_DIR / "crnn_training_history_v21.json"
DEFAULT_CRNN_V21_EVAL_PATH: Path = ARTIFACTS_DIR / "crnn_evaluation_report_v21.json"
DEFAULT_CRNN_V21_CURVES_PATH: Path = ARTIFACTS_DIR / "crnn_training_curves_v21.png"
DEFAULT_CRNN_V21_CAL_PLOT_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_reliability_v21.png"
DEFAULT_CRNN_V21_COMPARISON_PATH: Path = ARTIFACTS_DIR / "crnn_v21_vs_v20_comparison.json"

MODEL_V20_LABEL: str = "AlphaVision 2.0 \u2014 Original"
MODEL_V21_LABEL: str = "AlphaVision 2.1 \u2014 Improved"
MODEL_V22_LABEL: str = "AlphaVision 2.2 \u2014 Experimental"
DEFAULT_SEQUENCE_MODEL_VERSION: str = "v20"


@dataclass(frozen=True)
class SequenceModelVersionSpec:
    """Versioned sequence model registry entry pairing checkpoint, calibration, and measured summary."""

    version_key: str
    label: str
    short_description: str
    measured_characteristics: str
    preprocess_profile_name: str
    checkpoint_path: Path
    calibration_path: Path
    eval_report_path: Path
    history_path: Path
    curves_path: Path
    cal_plot_path: Path


SEQUENCE_MODEL_VERSIONS: dict[str, SequenceModelVersionSpec] = {
    "v20": SequenceModelVersionSpec(
        version_key="v20",
        label=MODEL_V20_LABEL,
        short_description=(
            "Original sequence recognition model. Retained as a baseline and alternative for users."
        ),
        measured_characteristics=(
            "Baseline (`512 px` max width, Otsu thresholding) | Raw synthetic CER: `13.11%` "
            "(probes `69.05%` exact) | Aggregate real CER: `38.84%` (`19.11%` IAM words, `23.57%` RWTH lines) | "
            "OOD rejection: `95.56%` | CPU latency: `83.3 ms` mean"
        ),
        preprocess_profile_name="v20",
        checkpoint_path=DEFAULT_CRNN_CHECKPOINT_PATH,
        calibration_path=DEFAULT_CRNN_CALIBRATION_PATH,
        eval_report_path=DEFAULT_CRNN_EVAL_PATH,
        history_path=DEFAULT_CRNN_HISTORY_PATH,
        curves_path=DEFAULT_CRNN_CURVES_ASSET_PATH,
        cal_plot_path=DEFAULT_CRNN_CAL_PLOT_ASSET_PATH,
    ),
    "v21": SequenceModelVersionSpec(
        version_key="v21",
        label=MODEL_V21_LABEL,
        short_description=(
            "Newer version with updated preprocessing, horizontal expansion, dual-threshold hysteresis, "
            "and thin-stroke preservation. Designed to improve recognition across varied handwriting."
        ),
        measured_characteristics=(
            "Newer experimental version (`1.25x` horizontal expansion to `640 px`) | Aggregate real CER: "
            "`38.40%` (`18.82%` IAM words, `21.50%` RWTH lines); halves real `O->D` & `r->h` confusions | "
            "OOD rejection: `97.78%` | Raw synthetic CER: `13.81%` (probes `64.29%` exact) | CPU latency: `101.0 ms` mean"
        ),
        preprocess_profile_name="v21",
        checkpoint_path=DEFAULT_CRNN_V21_CHECKPOINT_PATH,
        calibration_path=DEFAULT_CRNN_V21_CALIBRATION_PATH,
        eval_report_path=DEFAULT_CRNN_V21_EVAL_PATH,
        history_path=DEFAULT_CRNN_V21_HISTORY_PATH,
        curves_path=DEFAULT_CRNN_V21_CURVES_PATH,
        cal_plot_path=DEFAULT_CRNN_V21_CAL_PLOT_PATH,
    ),
    "v22": SequenceModelVersionSpec(
        version_key="v22",
        label=MODEL_V22_LABEL,
        short_description=(
            "New multi-scale handwriting recognition model supporting longer handwritten lines, "
            "mixed-case text, digits and punctuation."
        ),
        measured_characteristics=(
            "Multi-scale H=64 CRNN (74 chars + blank, <=1280 px, line & experimental page modes) | "
            "IAM line CER: `22.28%` (`18.89%` vs v2.0 `39.62%` on 300-line slice) | "
            "GNHK lines CER: `31.12%` | GNHK words CER: `33.69%` (`45.51%` vs v2.0 `34.64%` on 353-word slice) | "
            "Synth held-out CER: `20.10%` | CPU latency: `150.4 ms`/line, `2,918.2 ms`/page"
        ),
        preprocess_profile_name="v22",
        checkpoint_path=DEFAULT_CRNN_V22_CHECKPOINT_PATH,
        calibration_path=DEFAULT_CRNN_V22_CALIBRATION_PATH,
        eval_report_path=DEFAULT_CRNN_V22_EVAL_PATH,
        history_path=DEFAULT_CRNN_V22_HISTORY_PATH,
        curves_path=DEFAULT_CRNN_V22_CURVES_PATH,
        cal_plot_path=DEFAULT_CRNN_V22_CAL_PLOT_PATH,
    ),
}


def get_sequence_model_spec(version_or_label: str = DEFAULT_SEQUENCE_MODEL_VERSION) -> SequenceModelVersionSpec:
    """Resolve a SequenceModelVersionSpec by version key ('v20'|'v21'|'v22') or exact UI selector label."""
    if version_or_label in SEQUENCE_MODEL_VERSIONS:
        return SEQUENCE_MODEL_VERSIONS[version_or_label]
    for spec in SEQUENCE_MODEL_VERSIONS.values():
        if spec.label == version_or_label:
            return spec
    raise ValueError(f"Unknown AlphaVision sequence model selection: {version_or_label!r}.")


def encode_sequence_text(text: str) -> list[int]:
    """Encode a validated sequence of [A-Za-z ] into 1-indexed CTC target IDs."""
    if not isinstance(text, str) or len(text) == 0:
        raise ValueError("Target sequence text must be a non-empty string.")
    encoded: list[int] = []
    for ch in text:
        if ch not in CHAR_TO_CTC_INDEX:
            raise ValueError(
                f"Unsupported character {ch!r} in sequence {text!r}. Allowed: A-Z, a-z, space."
            )
        encoded.append(CHAR_TO_CTC_INDEX[ch])
    return encoded


def decode_ctc_indices(indices: list[int] | tuple[int, ...]) -> str:
    """Collapse consecutive duplicate frame IDs and strip CTC blanks (index 0)."""
    chars: list[str] = []
    prev: int | None = None
    for idx in indices:
        idx_int = int(idx)
        if idx_int != prev:
            if idx_int != CTC_BLANK_INDEX:
                if idx_int not in CTC_INDEX_TO_CHAR:
                    raise ValueError(f"Invalid CTC token index: {idx_int}.")
                chars.append(CTC_INDEX_TO_CHAR[idx_int])
            prev = idx_int
    return "".join(chars)


def is_valid_sequence_text(text: str) -> bool:
    """Return True if text is non-empty, contains only [A-Za-z ], and is not whitespace-only."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if not stripped:
        return False
    return all(ch in CHAR_TO_CTC_INDEX for ch in text)


@dataclass(frozen=True)
class CRNNTrainingConfig:
    """Hyperparameters and dataset mix configuration for AlphaVision 2.0 CRNN training."""

    epochs: int = 16
    batch_size: int = 32
    max_lr: float = 2.0e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    seed: int = DEFAULT_SEED
    num_threads: int = 8
    hidden_size: int = 128
    num_lstm_layers: int = 2
    dropout: float = 0.25
    max_seq_len: int = 18
    include_iam: bool = True
    train_samples_per_epoch: int = 24000
    val_samples_per_split: int = 1500
    profile: str = "v20"


def ensure_sequence_dirs() -> None:
    """Ensure sequence cache and artifact directories exist."""
    SEQ_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SEQ_V21_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
