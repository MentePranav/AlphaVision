"""Real handwriting datasets (IAM & GNHK), hybrid sequence collation, and train-only augmentations."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
import torch
from PIL import Image
from torch.utils.data import Dataset

from alphavision.data.synthetic_sequences import (
    CursiveFontSequenceRenderer,
    EMNISTByClassSequenceComposer,
    estimate_stroke_radius,
    sample_unbiased_text,
)
from alphavision.preprocessing._base import detect_polarity_and_normalize_bg
from alphavision.preprocessing.sequence import (
    _extract_sequence_foreground_mask,
    _fit_sequence_strip,
    _suppress_border_rule_lines,
    normalize_sequence_strip,
)
from alphavision.sequence_config import (
    SEQ_CNN_STRIDE,
    SEQ_DATA_DIR,
    SEQ_IMAGE_HEIGHT,
    SEQ_MAX_WIDTH,
    SEQ_MIN_WIDTH,
    SEQ_V21_DATA_DIR,
    SequencePreprocessProfile,
    V20_PREPROCESS_PROFILE,
    encode_sequence_text,
    get_preprocess_profile,
    is_valid_sequence_text,
)

GNHK_PARQUET_ENDPOINTS: dict[str, list[str]] = {
    "train": [
        "https://huggingface.co/api/datasets/radhakrishnadeshpande/gnhk-pagelevel/parquet/default/train/0.parquet",
        "https://huggingface.co/api/datasets/radhakrishnadeshpande/gnhk-pagelevel/parquet/default/train/1.parquet",
    ],
    "test": [
        "https://huggingface.co/api/datasets/radhakrishnadeshpande/gnhk-pagelevel/parquet/default/test/0.parquet",
    ],
}

IAM_WORDS_PARQUET_ENDPOINTS: dict[str, list[str]] = {
    "train": [
        "https://huggingface.co/api/datasets/priyank-m/IAM_words_text_recognition/parquet/default/train/0.parquet",
    ],
    "val": [
        "https://huggingface.co/api/datasets/priyank-m/IAM_words_text_recognition/parquet/default/val/0.parquet",
    ],
    "test": [
        "https://huggingface.co/api/datasets/priyank-m/IAM_words_text_recognition/parquet/default/test/0.parquet",
    ],
}

IAM_LINE_TEST_PARQUET_URL: str = (
    "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/test/0.parquet"
)

ALPHA_WORD_RE = re.compile(r"^[A-Za-z]{1,18}$")
ALPHA_LINE_RE = re.compile(r"^[A-Za-z]+(?: [A-Za-z]+)*$")


@dataclass(frozen=True)
class SequenceSampleRecord:
    """Single cached sequence sample pointing to a bright-on-dark PNG strip."""

    image_path: str
    text: str
    source: str  # "gnhk_word" | "gnhk_phrase" | "iam_word" | "iam_rwth_line"
    sample_key: str = ""


def _resolve_parquet_path(
    primary_dir: Path,
    fallback_dir: Path,
    filename: str,
) -> Path:
    primary = primary_dir / filename
    if primary.exists() and primary.stat().st_size > 1024:
        return primary
    # Only reuse global v2.0 raw parquet shards when extracting the configured v2.1 cache,
    # keeping isolated test directories (tmp_path) hermetically sealed.
    if primary_dir.parent.parent.resolve() == SEQ_V21_DATA_DIR.resolve():
        fallback = fallback_dir / filename
        if fallback.exists() and fallback.stat().st_size > 1024:
            return fallback
    return primary


def _download_file(url: str, dest: Path) -> Path:
    """Download a Parquet shard via resumable/streaming HTTP if not already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest

    print(f"Downloading {dest.name} ...", flush=True)
    tmp_path = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=(20, 180)) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(dest)
    print(f"Finished {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def _crop_to_canonical_strip(
    raw_img: np.ndarray,
    profile: SequencePreprocessProfile = V20_PREPROCESS_PROFILE,
) -> tuple[np.ndarray, int] | None:
    """Normalize an extracted real-world handwritten crop into (48, padded_w) white-on-black."""
    if raw_img.ndim == 3:
        gray = cv2.cvtColor(raw_img, cv2.COLOR_RGB2GRAY)
    else:
        gray = raw_img
    if min(gray.shape[:2]) < 6:
        return None

    fg_clean, _ = detect_polarity_and_normalize_bg(gray)
    if profile.suppress_edge_lines:
        fg_clean = _suppress_border_rule_lines(fg_clean)
    if float(fg_clean.max()) < 18.0 or int(np.count_nonzero(fg_clean >= 18.0)) < 6:
        return None
    clean_mask, _, bbox, is_multiline, excessive_clutter = _extract_sequence_foreground_mask(
        fg_clean, profile=profile
    )
    if bbox is None or is_multiline or excessive_clutter:
        return None
    strip_u8, valid_width, _, _ = _fit_sequence_strip(fg_clean, clean_mask, bbox, profile=profile)
    return strip_u8, valid_width


def _parse_gnhk_polygon(poly: dict[str, Any]) -> tuple[int, int, int, int] | None:
    xs = [int(poly[k]) for k in ("x0", "x1", "x2", "x3") if k in poly]
    ys = [int(poly[k]) for k in ("y0", "y1", "y2", "y3") if k in poly]
    if len(xs) < 2 or len(ys) < 2:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def prepare_gnhk_crops(
    seq_dir: Path = SEQ_DATA_DIR,
    val_page_fraction: float = 0.12,
    seed: int = 42,
    download: bool = True,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> dict[str, list[SequenceSampleRecord]]:
    """Download/extract GNHK (CC BY 4.0) handwritten word and short phrase crops."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    base_dir = seq_dir / "gnhk"
    manifest_file = base_dir / "manifest.json"
    if manifest_file.exists():
        raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        return {
            split: [SequenceSampleRecord(**row) for row in rows]
            for split, rows in raw_manifest.items()
        }

    raw_dir = base_dir / "raw_parquet"
    fallback_raw_dir = SEQ_DATA_DIR / "gnhk" / "raw_parquet"
    crops_dir = base_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: dict[str, list[SequenceSampleRecord]] = {"train": [], "val": [], "test": []}
    counter = 0

    for raw_split, urls in GNHK_PARQUET_ENDPOINTS.items():
        page_rows: list[tuple[str, bytes, list[dict[str, Any]]]] = []
        for idx, url in enumerate(urls):
            pq_name = f"gnhk_{raw_split}_{idx}.parquet"
            pq_path = _resolve_parquet_path(raw_dir, fallback_raw_dir, pq_name)
            if download:
                _download_file(url, pq_path)
            elif not pq_path.exists():
                raise FileNotFoundError(f"Missing cached GNHK parquet at {pq_path}.")
            table = pq.read_table(pq_path)
            for row_i in range(table.num_rows):
                fname = str(table["filename"][row_i].as_py())
                img_bytes = table["image"][row_i].as_py()["bytes"]
                ann_raw = table["annotations"][row_i].as_py()
                anns = json.loads(ann_raw) if isinstance(ann_raw, str) else ann_raw
                page_rows.append((fname, img_bytes, anns))

        if raw_split == "train":
            # Split strictly by page filename to prevent writer/page leakage into val
            indices = np.arange(len(page_rows))
            rng.shuffle(indices)
            n_val = max(1, int(round(len(page_rows) * val_page_fraction)))
            val_set = set(indices[:n_val].tolist())
        else:
            val_set = set()

        for page_idx, (_fname, img_bytes, anns) in enumerate(page_rows):
            target_split = (
                "test"
                if raw_split == "test"
                else ("val" if page_idx in val_set else "train")
            )
            with Image.open(io.BytesIO(img_bytes)) as pil_page:
                page_rgb = np.asarray(pil_page.convert("RGB"), dtype=np.uint8)
            ph, pw = page_rgb.shape[:2]

            # Group valid handwritten words by line_idx
            lines: dict[int, list[tuple[int, int, int, int, str]]] = {}
            for item in anns:
                if item.get("type") != "H":
                    continue
                txt = str(item.get("text", "")).strip()
                if not ALPHA_WORD_RE.match(txt):
                    continue
                box = _parse_gnhk_polygon(item.get("polygon", {}))
                if box is None:
                    continue
                x0, y0, x1, y1 = box
                margin = max(6, int(round(0.08 * max(1, y1 - y0))))
                x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
                x1, y1 = min(pw, x1 + margin), min(ph, y1 + margin)
                if (x1 - x0) < 10 or (y1 - y0) < 10:
                    continue
                line_id = int(item.get("line_idx", -1))
                lines.setdefault(line_id, []).append((x0, y0, x1, y1, txt))

            for line_id_key, line_words in lines.items():
                line_words.sort(key=lambda w: w[0])
                # 1. Isolated GNHK words
                for w_i, (x0, y0, x1, y1, txt) in enumerate(line_words):
                    res = _crop_to_canonical_strip(page_rgb[y0:y1, x0:x1], profile=active_profile)
                    if res is None:
                        continue
                    strip_u8, _ = res
                    out_file = crops_dir / target_split / f"gnhk_w_{counter:06d}.png"
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(strip_u8, mode="L").save(out_file)
                    s_key = f"gnhk_w_{raw_split}_{page_idx}_{line_id_key}_{w_i}"
                    records[target_split].append(
                        SequenceSampleRecord(str(out_file), txt, "gnhk_word", s_key)
                    )
                    counter += 1

                # 2. Adjacent 2-word real phrases on the same handwritten line
                for i in range(len(line_words) - 1):
                    w1 = line_words[i]
                    w2 = line_words[i + 1]
                    phrase_txt = f"{w1[4]} {w2[4]}"
                    if len(phrase_txt) > 18:
                        continue
                    px0 = min(w1[0], w2[0])
                    py0 = min(w1[1], w2[1])
                    px1 = max(w1[2], w2[2])
                    py1 = max(w1[3], w2[3])
                    # Guard against huge horizontal jumps across multi-column notes
                    if (w2[0] - w1[2]) > max(60, 2.0 * (py1 - py0)):
                        continue
                    res = _crop_to_canonical_strip(page_rgb[py0:py1, px0:px1], profile=active_profile)
                    if res is None:
                        continue
                    strip_u8, _ = res
                    out_file = crops_dir / target_split / f"gnhk_p_{counter:06d}.png"
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(strip_u8, mode="L").save(out_file)
                    s_key = f"gnhk_p_{raw_split}_{page_idx}_{line_id_key}_{i}"
                    records[target_split].append(
                        SequenceSampleRecord(str(out_file), phrase_txt, "gnhk_phrase", s_key)
                    )
                    counter += 1

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(
            {
                sp: [
                    {
                        "image_path": r.image_path,
                        "text": r.text,
                        "source": r.source,
                        "sample_key": r.sample_key,
                    }
                    for r in rows
                ]
                for sp, rows in records.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return records


def prepare_iam_word_crops(
    seq_dir: Path = SEQ_DATA_DIR,
    max_per_split: dict[str, int] | None = None,
    seed: int = 42,
    download: bool = True,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> dict[str, list[SequenceSampleRecord]]:
    """Download/extract IAM handwritten words (non-commercial research only)."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    base_dir = seq_dir / "iam_words"
    manifest_file = base_dir / "manifest.json"
    if manifest_file.exists():
        raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        return {
            split: [SequenceSampleRecord(**row) for row in rows]
            for split, rows in raw_manifest.items()
        }

    limits = max_per_split or {"train": 30000, "val": 4000, "test": 6000}
    raw_dir = base_dir / "raw_parquet"
    fallback_raw_dir = SEQ_DATA_DIR / "iam_words" / "raw_parquet"
    crops_dir = base_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: dict[str, list[SequenceSampleRecord]] = {"train": [], "val": [], "test": []}
    counter = 0

    for split, urls in IAM_WORDS_PARQUET_ENDPOINTS.items():
        all_rows: list[tuple[bytes, str]] = []
        for idx, url in enumerate(urls):
            pq_name = f"iam_words_{split}_{idx}.parquet"
            pq_path = _resolve_parquet_path(raw_dir, fallback_raw_dir, pq_name)
            if download:
                _download_file(url, pq_path)
            elif not pq_path.exists():
                raise FileNotFoundError(f"Missing cached IAM parquet at {pq_path}.")
            table = pq.read_table(pq_path)
            for r_i in range(table.num_rows):
                txt = str(table["text"][r_i].as_py()).strip()
                if not ALPHA_WORD_RE.match(txt):
                    continue
                img_bytes = table["image"][r_i].as_py()["bytes"]
                all_rows.append((img_bytes, txt))

        order = np.arange(len(all_rows))
        rng.shuffle(order)
        limit = limits.get(split, len(order))
        for idx_i in order:
            if len(records[split]) >= limit:
                break
            img_bytes, txt = all_rows[int(idx_i)]
            with Image.open(io.BytesIO(img_bytes)) as pil_word:
                arr = np.asarray(pil_word.convert("RGB"), dtype=np.uint8)
            res = _crop_to_canonical_strip(arr, profile=active_profile)
            if res is None:
                continue
            strip_u8, _ = res
            out_file = crops_dir / split / f"iam_w_{counter:06d}.png"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(strip_u8, mode="L").save(out_file)
            records[split].append(
                SequenceSampleRecord(str(out_file), txt, "iam_word", f"iam_{split}_{int(idx_i)}")
            )
            counter += 1

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(
            {
                sp: [
                    {
                        "image_path": r.image_path,
                        "text": r.text,
                        "source": r.source,
                        "sample_key": r.sample_key,
                    }
                    for r in rows
                ]
                for sp, rows in records.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return records


def prepare_iam_line_test_crops(
    seq_dir: Path = SEQ_DATA_DIR,
    max_chars: int = 32,
    max_samples: int = 400,
    download: bool = True,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> list[SequenceSampleRecord]:
    """Download/extract writer-disjoint RWTH Teklia/IAM-line alpha phrases fitting profile max_width."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    base_dir = seq_dir / "iam_lines_rwth_test"
    manifest_file = base_dir / "manifest.json"
    if manifest_file.exists():
        raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        return [SequenceSampleRecord(**row) for row in raw_manifest]

    raw_dir = base_dir / "raw_parquet"
    fallback_raw_dir = SEQ_DATA_DIR / "iam_lines_rwth_test" / "raw_parquet"
    crops_dir = base_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    pq_path = _resolve_parquet_path(raw_dir, fallback_raw_dir, "iam_line_test_0.parquet")
    if download:
        _download_file(IAM_LINE_TEST_PARQUET_URL, pq_path)
    elif not pq_path.exists():
        raise FileNotFoundError(f"Missing cached IAM-line test parquet at {pq_path}.")

    table = pq.read_table(pq_path)
    records: list[SequenceSampleRecord] = []
    for row_i in range(table.num_rows):
        if len(records) >= max_samples:
            break
        raw_txt = " ".join(str(table["text"][row_i].as_py()).split())
        if not raw_txt or len(raw_txt) > max_chars or not ALPHA_LINE_RE.match(raw_txt):
            continue
        img_bytes = table["image"][row_i].as_py()["bytes"]
        with Image.open(io.BytesIO(img_bytes)) as pil_line:
            arr = np.asarray(pil_line.convert("RGB"), dtype=np.uint8)
        res = _crop_to_canonical_strip(arr, profile=active_profile)
        if res is None:
            continue
        strip_u8, _ = res
        out_file = crops_dir / f"iam_rwth_{len(records):05d}.png"
        Image.fromarray(strip_u8, mode="L").save(out_file)
        records.append(
            SequenceSampleRecord(str(out_file), raw_txt, "iam_rwth_line", f"rwth_{row_i}")
        )

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text(
        json.dumps(
            [
                {
                    "image_path": r.image_path,
                    "text": r.text,
                    "source": r.source,
                    "sample_key": r.sample_key,
                }
                for r in records
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    return records


def _stitch_two_word_strips(
    strip1: np.ndarray,
    strip2: np.ndarray,
    gap_px: int,
    max_width: int = SEQ_MAX_WIDTH,
) -> np.ndarray | None:
    """Concatenate two (48, W) bright-on-dark word strips with explicit horizontal space."""
    def _trim_x(s: np.ndarray) -> np.ndarray:
        cols = np.where(s.max(axis=0) > 12)[0]
        if len(cols) == 0:
            return s
        return s[:, int(cols.min()) : int(cols.max()) + 1]

    s1 = _trim_x(strip1)
    s2 = _trim_x(strip2)
    total_content = s1.shape[1] + gap_px + s2.shape[1]
    if total_content + 16 > max_width:
        return None

    padded_w = max(
        SEQ_MIN_WIDTH,
        ((total_content + 16 + SEQ_CNN_STRIDE - 1) // SEQ_CNN_STRIDE) * SEQ_CNN_STRIDE,
    )
    canvas = np.zeros((SEQ_IMAGE_HEIGHT, padded_w), dtype=np.uint8)
    x = 8
    canvas[:, x : x + s1.shape[1]] = s1
    x += s1.shape[1] + gap_px
    canvas[:, x : x + s2.shape[1]] = s2
    return canvas


def augment_sequence_strip(
    strip_u8: np.ndarray,
    rng: np.random.Generator,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> np.ndarray:
    """Apply subtle train-only augmentations (slant, brightness, noise, thick-only erosion)."""
    prof = get_preprocess_profile(profile) if isinstance(profile, str) else profile
    h, w = strip_u8.shape
    out = strip_u8.copy()
    is_v21 = prof.name != "v20"

    if rng.random() < 0.55:
        max_ang = 2.5 if is_v21 else 3.0
        max_sh = 0.10 if is_v21 else 0.12
        angle = float(rng.uniform(-max_ang, max_ang))
        shear = float(rng.uniform(-max_sh, max_sh))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, float(rng.uniform(0.92, 1.06)))
        mat[0, 1] += shear
        out = cv2.warpAffine(
            out,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    m_roll = float(rng.random())
    if m_roll < 0.20:
        out = cv2.dilate(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
    elif m_roll < 0.34:
        if not is_v21 or estimate_stroke_radius(out) >= 2.2:
            out = cv2.erode(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
        else:
            gain_thin = float(rng.uniform(0.72, 0.95))
            out = np.clip(out.astype(np.float32) * gain_thin, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        gain = float(rng.uniform(0.80, 1.15))
        out = np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    if rng.random() < 0.25:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 8.0)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


class HybridSequenceDataset(Dataset):
    """Mixed real + unbiased arbitrary synthetic sequence dataset for CRNN CTC training."""

    def __init__(
        self,
        real_records: Sequence[SequenceSampleRecord],
        emnist_composer: EMNISTByClassSequenceComposer | None,
        font_renderer: CursiveFontSequenceRenderer | None,
        epoch_size: int,
        is_train: bool = True,
        norm_mean: float = 0.5,
        norm_std: float = 0.5,
        real_fraction: float = 0.45,
        font_fraction: float = 0.35,
        seed: int = 42,
        profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
    ) -> None:
        self.real_records = [r for r in real_records if is_valid_sequence_text(r.text)]
        self.emnist_composer = emnist_composer
        self.font_renderer = font_renderer
        self.epoch_size = int(epoch_size)
        self.is_train = is_train
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        self.real_fraction = real_fraction if self.real_records else 0.0
        self.font_fraction = font_fraction
        self.rng = np.random.default_rng(seed)
        self.profile = (
            get_preprocess_profile(profile) if isinstance(profile, str) else profile
        )

    def __len__(self) -> int:
        return self.epoch_size

    def _load_real_item(self) -> tuple[np.ndarray, str]:
        rec = self.real_records[int(self.rng.integers(0, len(self.real_records)))]
        with Image.open(rec.image_path) as im:
            strip1 = np.asarray(im.convert("L"), dtype=np.uint8)
        text = rec.text

        # 25% of single real words get paired with another real word to train real multi-word spacing
        if " " not in text and len(self.real_records) > 1 and self.rng.random() < 0.25:
            rec2 = self.real_records[int(self.rng.integers(0, len(self.real_records)))]
            if " " not in rec2.text:
                with Image.open(rec2.image_path) as im2:
                    strip2 = np.asarray(im2.convert("L"), dtype=np.uint8)
                stitched = _stitch_two_word_strips(
                    strip1,
                    strip2,
                    gap_px=int(self.rng.integers(14, 36)),
                    max_width=self.profile.max_width,
                )
                if stitched is not None:
                    strip1 = stitched
                    text = f"{text} {rec2.text}"

        if self.is_train:
            strip1 = augment_sequence_strip(strip1, self.rng, profile=self.profile)
        return strip1, text

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        roll = float(self.rng.random())
        if roll < self.real_fraction:
            strip_u8, text = self._load_real_item()
        elif roll < self.real_fraction + self.font_fraction and self.font_renderer is not None:
            text = sample_unbiased_text(self.rng, mode="mixed", profile=self.profile)
            strip_u8, _ = self.font_renderer.render_sequence(text, self.rng)
        elif self.emnist_composer is not None:
            text = sample_unbiased_text(self.rng, mode="mixed", profile=self.profile)
            strip_u8, _ = self.emnist_composer.render_sequence(text, self.rng)
        else:
            strip_u8, text = self._load_real_item()

        tensor = normalize_sequence_strip(
            strip_u8, norm_mean=self.norm_mean, norm_std=self.norm_std
        )
        target = torch.tensor(encode_sequence_text(text), dtype=torch.long)
        return tensor, target, text


class FixedSequenceDataset(Dataset):
    """Deterministic validation or test dataset over pre-generated or real sequence samples."""

    def __init__(
        self,
        items: Sequence[tuple[np.ndarray, str]],
        norm_mean: float = 0.5,
        norm_std: float = 0.5,
    ) -> None:
        self.items = [(arr, txt) for arr, txt in items if is_valid_sequence_text(txt)]
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)

    @classmethod
    def from_records(
        cls,
        records: Sequence[SequenceSampleRecord],
        limit: int | None = None,
        norm_mean: float = 0.5,
        norm_std: float = 0.5,
    ) -> FixedSequenceDataset:
        loaded: list[tuple[np.ndarray, str]] = []
        subset = records[:limit] if limit is not None else records
        for rec in subset:
            if not is_valid_sequence_text(rec.text):
                continue
            with Image.open(rec.image_path) as im:
                loaded.append((np.asarray(im.convert("L"), dtype=np.uint8), rec.text))
        return cls(loaded, norm_mean=norm_mean, norm_std=norm_std)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        strip_u8, text = self.items[idx]
        tensor = normalize_sequence_strip(
            strip_u8, norm_mean=self.norm_mean, norm_std=self.norm_std
        )
        target = torch.tensor(encode_sequence_text(text), dtype=torch.long)
        return tensor, target, text


def sequence_collate_fn(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Right-pad variable-width (1, 48, W) tensors to batch max width and pack CTC targets."""
    batch_size = len(batch)
    max_w = max(int(item[0].shape[2]) for item in batch)
    max_w = max(SEQ_MIN_WIDTH, ((max_w + SEQ_CNN_STRIDE - 1) // SEQ_CNN_STRIDE) * SEQ_CNN_STRIDE)

    # Pad with exact normalized background value (bottom-left/border value of each sample)
    padded_imgs = torch.empty((batch_size, 1, SEQ_IMAGE_HEIGHT, max_w), dtype=torch.float32)
    input_lengths = torch.empty((batch_size,), dtype=torch.long)
    target_lengths = torch.empty((batch_size,), dtype=torch.long)
    targets_list: list[torch.Tensor] = []
    texts: list[str] = []

    for i, (img_t, tgt_t, txt) in enumerate(batch):
        w = int(img_t.shape[2])
        bg_pad = float(img_t[0, 0, -1].item())
        padded_imgs[i].fill_(bg_pad)
        padded_imgs[i, :, :, :w] = img_t
        input_lengths[i] = max(1, w // SEQ_CNN_STRIDE)
        target_lengths[i] = int(tgt_t.numel())
        targets_list.append(tgt_t)
        texts.append(txt)

    concat_targets = torch.cat(targets_list, dim=0)
    return padded_imgs, concat_targets, input_lengths, target_lengths, texts
