"""Configuration, expanded lexicon-free vocabulary, licensing metadata, and isolated paths for AlphaVision 2.2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from alphavision.config import ARTIFACTS_DIR, DATA_DIR, DEFAULT_SEED

# Exact user-approved character vocabulary (74 characters + blank = 75 CTC classes)
V22_CHARS: str = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ".,'\"?!-:;() "
)
if len(V22_CHARS) != 74 or len(set(V22_CHARS)) != 74:
    raise AssertionError("V22_CHARS must contain exactly 74 unique characters.")

V22_BLANK_INDEX: int = 0
V22_BLANK_TOKEN: str = "<blank>"
V22_VOCAB: tuple[str, ...] = (V22_BLANK_TOKEN, *tuple(V22_CHARS))
V22_NUM_CLASSES: int = len(V22_VOCAB)  # 75
V22_SPACE_INDEX: int = V22_VOCAB.index(" ")  # 74

V22_CHAR_TO_INDEX: dict[str, int] = {
    ch: idx for idx, ch in enumerate(V22_VOCAB) if idx != V22_BLANK_INDEX
}
V22_INDEX_TO_CHAR: dict[int, str] = {
    idx: ch for idx, ch in enumerate(V22_VOCAB) if idx != V22_BLANK_INDEX
}
V22_SUPPORTED_SET: frozenset[str] = frozenset(V22_CHARS)

# Image and sequence geometry for v2.2 multi-scale line recognition
V22_IMAGE_HEIGHT: int = 64
V22_INNER_HEIGHT: int = 52
V22_MIN_WIDTH: int = 64
V22_MAX_WIDTH: int = 1280
V22_CNN_STRIDE: int = 4  # T = W // 4 (up to 320 CTC time steps)

# Experimental vs default production page-segmentation registry (production stays default)
V22_PAGE_SEG_PRODUCTION: str = "production"
V22_PAGE_SEG_APPROACH_B: str = "approach_b"
DEFAULT_V22_PAGE_SEGMENTATION_METHOD: str = V22_PAGE_SEG_PRODUCTION
V22_PAGE_SEGMENTATION_LABELS: dict[str, str] = {
    V22_PAGE_SEG_PRODUCTION: "Production Segmenter (Default RLSA + DP)",
    V22_PAGE_SEG_APPROACH_B: "Experimental Approach B (Vertical-Stroke Strip Tracking)",
}


def resolve_v22_segmentation_method(method_or_label: str | None = None) -> str:
    """Resolve segmentation key or UI selector label to canonical identifier."""
    if method_or_label is None:
        return DEFAULT_V22_PAGE_SEGMENTATION_METHOD
    if method_or_label in V22_PAGE_SEGMENTATION_LABELS:
        return method_or_label
    for key, label in V22_PAGE_SEGMENTATION_LABELS.items():
        if label == method_or_label:
            return key
    raise ValueError(
        f"Unknown AlphaVision 2.2 page segmentation method {method_or_label!r}; "
        f"expected one of {tuple(V22_PAGE_SEGMENTATION_LABELS)}."
    )

# Strict artifact & dataset cache isolation (never touches v1.0, v2.0, or v2.1)
SEQ_V22_DATA_DIR: Path = DATA_DIR / "sequences_v22"
DEFAULT_CRNN_V22_STAGE1_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "alphavision_crnn_v22_stage1.pt"
DEFAULT_CRNN_V22_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "alphavision_crnn_v22.pt"
DEFAULT_CRNN_V22_CALIBRATION_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_v22.json"
DEFAULT_CRNN_V22_HISTORY_PATH: Path = ARTIFACTS_DIR / "crnn_training_history_v22.json"
DEFAULT_CRNN_V22_CURVES_PATH: Path = ARTIFACTS_DIR / "crnn_training_curves_v22.png"
DEFAULT_CRNN_V22_CAL_PLOT_PATH: Path = ARTIFACTS_DIR / "crnn_calibration_reliability_v22.png"
DEFAULT_CRNN_V22_EVAL_PATH: Path = ARTIFACTS_DIR / "crnn_evaluation_report_v22.json"
DEFAULT_CRNN_V22_COMPARISON_PATH: Path = ARTIFACTS_DIR / "crnn_v22_comparison.json"

IAM_LINE_PARQUET_ENDPOINTS: dict[str, str] = {
    "train": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/train/0.parquet",
    "val": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/validation/0.parquet",
    "test": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/test/0.parquet",
}


@dataclass(frozen=True)
class DatasetProvenanceSpec:
    """Explicit licensing, attribution, split policy, and usage constraints for each dataset."""

    dataset_id: str
    display_name: str
    source_reference: str
    license_name: str
    commercial_permitted: bool
    permitted_use: str
    attribution_notice: str
    split_integrity: str


V22_DATASET_PROVENANCE: dict[str, DatasetProvenanceSpec] = {
    "gnhk": DatasetProvenanceSpec(
        dataset_id="gnhk",
        display_name="GNHK (GoodNotes Handwriting Kollection)",
        source_reference="GoodNotes/GNHK-dataset; HF mirror radhakrishnadeshpande/gnhk-pagelevel",
        license_name="CC BY 4.0",
        commercial_permitted=True,
        permitted_use="Commercial and research use allowed with attribution.",
        attribution_notice=(
            "Lee, A. W. C., Chung, J., & Lee, M. (2021). 'GNHK: A Dataset for English "
            "Handwriting in the Wild' (ICDAR 2021). Licensed under CC BY 4.0."
        ),
        split_integrity=(
            "Page-level split: 515 raw train pages partitioned by page into train/val; "
            "172 test pages strictly disjoint (0 filename or image SHA-256 overlap)."
        ),
    ),
    "emnist_byclass": DatasetProvenanceSpec(
        dataset_id="emnist_byclass",
        display_name="EMNIST ByClass (Letters + Digits)",
        source_reference="NIST Special Database 19 via torchvision.datasets.EMNIST(split='byclass')",
        license_name="Public Domain / NIST Dataset Terms",
        commercial_permitted=True,
        permitted_use="Permissive use for isolated characters/digits composed synthetically.",
        attribution_notice="Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). EMNIST.",
        split_integrity=(
            "Stratified train/val inside train=True only; EMNIST test=True strictly isolated "
            "to held-out synthetic/arbitrary sequence testing."
        ),
    ),
    "synthetic_ofl_fonts": DatasetProvenanceSpec(
        dataset_id="synthetic_ofl_fonts",
        display_name="Local Script & System Fonts (Train/Held-Out Split)",
        source_reference="Installed handwriting/print TTF fonts with disjoint test fonts",
        license_name="Permissive Synthetic Rendering",
        commercial_permitted=True,
        permitted_use="Supplementary training/evaluation only; never replaces real handwriting.",
        attribution_notice="Train fonts isolated from held-out test fonts (PRISTINA.TTF, mvboli.ttf).",
        split_integrity="Font-disjoint train vs. held-out test.",
    ),
    "iam_line": DatasetProvenanceSpec(
        dataset_id="iam_line",
        display_name="IAM Handwriting Database (RWTH Aachen Line Split)",
        source_reference="FKI Bern IAM Database; OpenSLR SLR56 Aachen splits via Teklia/IAM-line",
        license_name="Non-Commercial Research Only (Original IAM Terms Override Mirror Metadata)",
        commercial_permitted=False,
        permitted_use=(
            "Non-commercial research and experimentation ONLY. Excluded under --permissive-only. "
            "Do NOT redistribute images, labels, or restricted derived artifacts."
        ),
        attribution_notice=(
            "Marti, U.-V., & Bunke, H. (2002). The IAM-database: an English sentence database "
            "for offline handwriting recognition (IJDAR 2002); RWTH Aachen split (OpenSLR SLR56)."
        ),
        split_integrity=(
            "Strict writer-disjoint Aachen partition: 6,482 train / 976 validation / 2,915 test lines. "
            "IAM random word splits (priyank-m/IAM_words) are excluded in v2.2 to prevent test-writer leakage."
        ),
    ),
}


class UnsupportedV22CharacterError(ValueError):
    """Raised explicitly when input target text contains characters outside the v2.2 vocabulary."""

    def __init__(self, text: str, unsupported_chars: Sequence[str]) -> None:
        self.text = text
        self.unsupported_chars = tuple(unsupported_chars)
        desc = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in self.unsupported_chars)
        super().__init__(
            f"Unsupported character(s) for AlphaVision 2.2 vocabulary: {desc}. "
            "Supported characters are [A-Za-z0-9 .,'\"?!-:;()]."
        )


def find_unsupported_v22_chars(text: str) -> tuple[str, ...]:
    """Return distinct characters in text outside V22_CHARS, preserving first-seen order."""
    seen: list[str] = []
    for ch in text:
        if ch not in V22_SUPPORTED_SET and ch not in seen:
            seen.append(ch)
    return tuple(seen)


def is_valid_v22_text(text: str) -> bool:
    """Return True if text is non-empty, not whitespace-only, and 100% covered by V22_CHARS."""
    if not isinstance(text, str):
        return False
    if not text.strip():
        return False
    return all(ch in V22_SUPPORTED_SET for ch in text)


def encode_v22_text(text: str) -> list[int]:
    """Encode a target string strictly using V22_CHAR_TO_INDEX without silent stripping."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Target sequence text must be a non-empty, non-whitespace string.")
    unsupported = find_unsupported_v22_chars(text)
    if unsupported:
        raise UnsupportedV22CharacterError(text, unsupported)
    return [V22_CHAR_TO_INDEX[ch] for ch in text]


def decode_v22_ctc_indices(indices: Sequence[int]) -> str:
    """Collapse CTC duplicates and blanks using V22_INDEX_TO_CHAR while preserving inner spaces."""
    chars: list[str] = []
    prev: int | None = None
    for raw_idx in indices:
        idx = int(raw_idx)
        if idx != prev:
            if idx != V22_BLANK_INDEX:
                if idx not in V22_INDEX_TO_CHAR:
                    raise ValueError(f"Invalid AlphaVision 2.2 CTC token index: {idx}.")
                chars.append(V22_INDEX_TO_CHAR[idx])
            prev = idx
    return "".join(chars).strip(" ")


@dataclass(frozen=True)
class CRNNV22TrainingConfig:
    """Staged CPU-feasible training configuration for AlphaVision 2.2 MultiScaleLineCRNN."""

    stage1_epochs: int = 10
    stage2_epochs: int = 6
    stage1_samples_per_epoch: int = 7500
    stage2_samples_per_epoch: int = 5800
    val_samples_per_split: int = 800
    stage1_max_lr: float = 2.0e-3
    stage2_max_lr: float = 4.5e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 5.0
    seed: int = DEFAULT_SEED
    num_threads: int = 4
    hidden_size: int = 192
    num_lstm_layers: int = 2
    attn_heads: int = 6
    dropout: float = 0.20
    include_iam: bool = True
    max_width_stage1: int = 640
    max_width_stage2: int = V22_MAX_WIDTH


def ensure_v22_dirs() -> None:
    """Ensure isolated v2.2 dataset cache and artifact parent directories exist."""
    SEQ_V22_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
