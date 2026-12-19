"""Dataset preparation, strict Aachen/page-disjoint split guards, augmentations, and width-bucket batching (v2.2)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler

from alphavision.data.v22_synthetic import V22SyntheticSequenceGenerator
from alphavision.preprocessing.v22 import preprocess_v22_image
from alphavision.sequence_config import SEQ_DATA_DIR
from alphavision.v22_config import (
    DEFAULT_SEED,
    SEQ_V22_DATA_DIR,
    V22_CNN_STRIDE,
    V22_IMAGE_HEIGHT,
    V22_MAX_WIDTH,
    V22_MIN_WIDTH,
    encode_v22_text,
    is_valid_v22_text,
)

IAM_TRAIN_PARQUET: Path = SEQ_V22_DATA_DIR / "iam_lines" / "raw_parquet" / "iam_line_train_0.parquet"
IAM_VAL_PARQUET: Path = SEQ_DATA_DIR / "probe" / "iam_line_val.parquet"
IAM_TEST_PARQUET: Path = SEQ_DATA_DIR / "iam_lines_rwth_test" / "raw_parquet" / "iam_line_test_0.parquet"

GNHK_TRAIN_PARQUETS: tuple[Path, ...] = (
    SEQ_DATA_DIR / "gnhk" / "raw_parquet" / "gnhk_train_0.parquet",
    SEQ_DATA_DIR / "gnhk" / "raw_parquet" / "gnhk_train_1.parquet",
)
GNHK_TEST_PARQUET: Path = SEQ_DATA_DIR / "gnhk" / "raw_parquet" / "gnhk_test_0.parquet"

V22_CACHE_DIR: Path = SEQ_V22_DATA_DIR / "cache"


@dataclass(frozen=True)
class V22SampleRecord:
    """Metadata descriptor for one preprocessed cached H=64 v2.2 sequence strip."""

    sample_id: str
    image_rel_path: str
    text: str
    valid_width: int
    padded_width: int
    dataset: str
    split: str
    writer_or_page_id: str
    commercial_permitted: bool


def ctc_min_required_frames(target_indices: Sequence[int]) -> int:
    """Exact minimum CTC frame length needed to emit target_indices (counting adjacent repeats)."""
    if not target_indices:
        return 1
    repeats = sum(1 for i in range(len(target_indices) - 1) if target_indices[i] == target_indices[i + 1])
    return len(target_indices) + repeats


def _save_strip_to_cache(
    strip_chw: np.ndarray,
    cache_path: Path,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(strip_chw[0] * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(cache_path)


def verify_iam_line_disjoint_hashes() -> dict[str, int]:
    """Verify zero SHA-256 image overlap across IAM-line Aachen train / val / test parquets."""
    split_paths = {"train": IAM_TRAIN_PARQUET, "val": IAM_VAL_PARQUET, "test": IAM_TEST_PARQUET}
    seen_hashes: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for split_name, pq_path in split_paths.items():
        if not pq_path.exists():
            continue
        table = pq.read_table(pq_path, columns=["image"])
        s: set[str] = set()
        for row in table["image"].to_pylist():
            s.add(hashlib.sha256(row["bytes"]).hexdigest())
        seen_hashes[split_name] = s
        counts[split_name] = len(table)

    names = list(seen_hashes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = len(seen_hashes[a] & seen_hashes[b])
            if overlap > 0:
                raise RuntimeError(f"Leakage detected! {overlap} overlapping IAM images between {a} and {b}.")
    return counts


def prepare_iam_line_cache(
    split: str,
    *,
    cache_root: Path = V22_CACHE_DIR,
    max_samples: int | None = None,
) -> list[V22SampleRecord]:
    """Preprocess and cache Teklia/IAM-line split (train, val, or test) without leaking splits."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid IAM split {split!r}")
    pq_map = {"train": IAM_TRAIN_PARQUET, "val": IAM_VAL_PARQUET, "test": IAM_TEST_PARQUET}
    pq_path = pq_map[split]
    if not pq_path.exists():
        raise FileNotFoundError(f"IAM-line parquet missing for split={split}: {pq_path}")

    manifest_path = cache_root / f"iam_line_{split}" / "manifest.jsonl"
    if manifest_path.exists() and max_samples is None:
        return load_manifest(manifest_path)

    verify_iam_line_disjoint_hashes()

    pf = pq.ParquetFile(pq_path)
    records: list[V22SampleRecord] = []
    idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["image", "text"]):
        rows = batch.to_pylist()
        for row in rows:
            if max_samples is not None and len(records) >= max_samples:
                break
            text = str(row["text"])
            if not is_valid_v22_text(text):
                idx += 1
                continue
            encoded = encode_v22_text(text)
            pil_img = Image.open(io.BytesIO(row["image"]["bytes"]))
            prep = preprocess_v22_image(pil_img, apply_deskew=False)
            if prep.is_blank or prep.tensor_chw is None:
                idx += 1
                continue
            t_frames = prep.valid_width // V22_CNN_STRIDE
            if t_frames < ctc_min_required_frames(encoded):
                idx += 1
                continue

            sample_id = f"iam_{split}_{idx:05d}"
            rel_path = f"iam_line_{split}/{sample_id}.png"
            _save_strip_to_cache(prep.tensor_chw, cache_root / rel_path)
            records.append(
                V22SampleRecord(
                    sample_id=sample_id,
                    image_rel_path=rel_path,
                    text=text,
                    valid_width=int(prep.valid_width),
                    padded_width=int(prep.tensor_chw.shape[2]),
                    dataset="iam_line",
                    split=split,
                    writer_or_page_id=sample_id,
                    commercial_permitted=False,
                )
            )
            idx += 1
        if max_samples is not None and len(records) >= max_samples:
            break

    save_manifest(manifest_path, records)
    return records


def _is_gnhk_val_page(filename: str) -> bool:
    digest = int(hashlib.sha256(filename.encode("utf-8")).hexdigest()[:8], 16)
    return (digest % 100) < 15


def _extract_poly_points(poly_dict: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            [float(poly_dict["x0"]), float(poly_dict["y0"])],
            [float(poly_dict["x1"]), float(poly_dict["y1"])],
            [float(poly_dict["x2"]), float(poly_dict["y2"])],
            [float(poly_dict["x3"]), float(poly_dict["y3"])],
        ],
        dtype=np.float32,
    )


def _fit_line_quad_polygon(word_polys: list[np.ndarray]) -> np.ndarray:
    """Fit a tightly aligned 4-point quad polygon spanning a full line of word polygons."""
    all_pts = np.concatenate(word_polys, axis=0)
    center = all_pts.mean(axis=0)
    centered = all_pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))].copy()
    if major[0] < 0 or (abs(major[0]) < 1e-4 and major[1] < 0):
        major = -major
    minor = np.array([-major[1], major[0]], dtype=np.float32)
    if minor[1] < 0:
        minor = -minor

    proj_u = centered @ major
    proj_v = centered @ minor
    u_min, u_max = float(proj_u.min()), float(proj_u.max())
    v_min, v_max = float(proj_v.min()), float(proj_v.max())
    return np.stack(
        [
            center + u_min * major + v_min * minor,
            center + u_max * major + v_min * minor,
            center + u_max * major + v_max * minor,
            center + u_min * major + v_max * minor,
        ],
        axis=0,
    ).astype(np.float32)


def _verify_gnhk_page_disjointness() -> None:
    if not GNHK_TEST_PARQUET.exists():
        return
    test_names = set(pq.read_table(GNHK_TEST_PARQUET, columns=["filename"])["filename"].to_pylist())
    for p in GNHK_TRAIN_PARQUETS:
        if p.exists():
            train_names = set(pq.read_table(p, columns=["filename"])["filename"].to_pylist())
            overlap = test_names & train_names
            if overlap:
                raise RuntimeError(f"GNHK page leakage between {p.name} and test: {sorted(overlap)[:5]}")


def prepare_gnhk_v22_cache(
    split: str,
    *,
    cache_root: Path = V22_CACHE_DIR,
    include_words: bool = True,
    include_lines: bool = True,
    max_pages: int | None = None,
) -> list[V22SampleRecord]:
    """Extract polygon-rectified GNHK words and reconstructed lines cleanly split by page."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid GNHK split {split!r}")
    manifest_path = cache_root / f"gnhk_{split}" / "manifest.jsonl"
    if manifest_path.exists() and max_pages is None:
        return load_manifest(manifest_path)

    _verify_gnhk_page_disjointness()

    parquets = (GNHK_TEST_PARQUET,) if split == "test" else GNHK_TRAIN_PARQUETS
    records: list[V22SampleRecord] = []
    pages_seen = 0

    for pq_path in parquets:
        if not pq_path.exists():
            raise FileNotFoundError(f"GNHK parquet missing: {pq_path}")
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=8, columns=["image", "filename", "annotations"]):
            for row in batch.to_pylist():
                fname = str(row["filename"])
                if split == "train" and _is_gnhk_val_page(fname):
                    continue
                if split == "val" and not _is_gnhk_val_page(fname):
                    continue
                if max_pages is not None and pages_seen >= max_pages:
                    break

                pages_seen += 1
                pil_page = ImageOps.exif_transpose(Image.open(io.BytesIO(row["image"]["bytes"]))).convert("L")
                gray_page = np.asarray(pil_page, dtype=np.uint8)
                anns = json.loads(row["annotations"])
                stem = Path(fname).stem

                # 1. Polygon-rectified handwritten words (type == "H")
                by_line: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = {}
                for wi, ann in enumerate(anns):
                    txt = str(ann.get("text", "")).strip()
                    lidx = int(ann.get("line_idx", -1))
                    poly_raw = ann.get("polygon")
                    if not poly_raw:
                        continue
                    poly_pts = _extract_poly_points(poly_raw)
                    if lidx >= 0:
                        by_line.setdefault(lidx, []).append((ann, poly_pts))

                    if not include_words or ann.get("type") != "H":
                        continue
                    if "%math%" in txt or "%SC%" in txt or "%NA%" in txt or (txt.startswith("%") and txt.endswith("%")):
                        continue
                    if not is_valid_v22_text(txt):
                        continue

                    encoded = encode_v22_text(txt)
                    prep = preprocess_v22_image(gray_page, polygon=poly_pts, apply_deskew=False)
                    if prep.is_blank or prep.tensor_chw is None:
                        continue
                    if (prep.valid_width // V22_CNN_STRIDE) < ctc_min_required_frames(encoded):
                        continue

                    sid = f"gnhk_{split}_{stem}_w{wi:03d}"
                    rel_path = f"gnhk_{split}/{sid}.png"
                    _save_strip_to_cache(prep.tensor_chw, cache_root / rel_path)
                    records.append(
                        V22SampleRecord(
                            sample_id=sid,
                            image_rel_path=rel_path,
                            text=txt,
                            valid_width=int(prep.valid_width),
                            padded_width=int(prep.tensor_chw.shape[2]),
                            dataset="gnhk_word",
                            split=split,
                            writer_or_page_id=fname,
                            commercial_permitted=True,
                        )
                    )

                # 2. Reconstructed full handwritten line strips using polygon union box
                if include_lines:
                    for lidx, items in sorted(by_line.items()):
                        if len(items) < 2:
                            continue
                        # Sort tokens left-to-right within the line
                        items_sorted = sorted(items, key=lambda pair: float(pair[1][:, 0].mean()))
                        tokens: list[str] = []
                        polys: list[np.ndarray] = []
                        has_handwritten = False
                        bad_line = False
                        for ann, poly_pts in items_sorted:
                            tok = str(ann.get("text", "")).strip()
                            if not tok:
                                continue
                            if "%math%" in tok or "%SC%" in tok or "%NA%" in tok or (tok.startswith("%") and tok.endswith("%")):
                                bad_line = True
                                break
                            if ann.get("type") == "H":
                                has_handwritten = True
                            tokens.append(tok)
                            polys.append(poly_pts)

                        if bad_line or not has_handwritten or len(tokens) < 2:
                            continue
                        line_text = " ".join(tokens)
                        if not is_valid_v22_text(line_text):
                            continue
                        encoded = encode_v22_text(line_text)
                        line_poly = _fit_line_quad_polygon(polys)
                        prep = preprocess_v22_image(gray_page, polygon=line_poly, apply_deskew=False)
                        if prep.is_blank or prep.tensor_chw is None:
                            continue
                        if (prep.valid_width // V22_CNN_STRIDE) < ctc_min_required_frames(encoded):
                            continue

                        sid = f"gnhk_{split}_{stem}_l{lidx:03d}"
                        rel_path = f"gnhk_{split}/{sid}.png"
                        _save_strip_to_cache(prep.tensor_chw, cache_root / rel_path)
                        records.append(
                            V22SampleRecord(
                                sample_id=sid,
                                image_rel_path=rel_path,
                                text=line_text,
                                valid_width=int(prep.valid_width),
                                padded_width=int(prep.tensor_chw.shape[2]),
                                dataset="gnhk_line",
                                split=split,
                                writer_or_page_id=fname,
                                commercial_permitted=True,
                            )
                        )
            if max_pages is not None and pages_seen >= max_pages:
                break

    save_manifest(manifest_path, records)
    return records


def prepare_synthetic_v22_cache(
    split: str,
    *,
    num_samples: int,
    seed: int = 2201,
    cache_root: Path = V22_CACHE_DIR,
) -> list[V22SampleRecord]:
    """Generate and cache diverse synthetic EMNIST+font strips for train, val, or test."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid synthetic split {split!r}")
    manifest_path = cache_root / f"synthetic_{split}" / "manifest.jsonl"
    if manifest_path.exists():
        existing = load_manifest(manifest_path)
        if len(existing) >= num_samples:
            return existing[:num_samples]

    gen = V22SyntheticSequenceGenerator(split=split, seed=seed)
    records: list[V22SampleRecord] = []
    attempts = 0
    while len(records) < num_samples and attempts < num_samples * 3:
        attempts += 1
        max_len = 22 if (attempts % 3 != 0) else 44
        sample = gen.generate_sample(max_len=max_len)
        if sample is None or not is_valid_v22_text(sample.text):
            continue
        encoded = encode_v22_text(sample.text)
        if (sample.valid_width // V22_CNN_STRIDE) < ctc_min_required_frames(encoded):
            continue

        sid = f"syn_{split}_{len(records):05d}"
        rel_path = f"synthetic_{split}/{sid}.png"
        full_p = cache_root / rel_path
        full_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sample.strip_u8, mode="L").save(full_p)
        records.append(
            V22SampleRecord(
                sample_id=sid,
                image_rel_path=rel_path,
                text=sample.text,
                valid_width=int(sample.valid_width),
                padded_width=int(sample.strip_u8.shape[1]),
                dataset=sample.source_tag,
                split=split,
                writer_or_page_id=sample.source_tag,
                commercial_permitted=True,
            )
        )

    save_manifest(manifest_path, records)
    return records


def save_manifest(path: Path, records: Sequence[V22SampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.__dict__) + "\n")


def load_manifest(path: Path) -> list[V22SampleRecord]:
    out: list[V22SampleRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(V22SampleRecord(**json.loads(line)))
    return out


def augment_v22_strip_u8(strip_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Character-preserving mild grayscale augmentation for training strips."""
    img = strip_u8.astype(np.float32) / 255.0
    h, w = img.shape

    # 1. Mild horizontal stretch/compression while respecting H=64 and CTC frame feasibility
    if float(rng.random()) < 0.55:
        scale_x = float(rng.uniform(0.90, 1.14))
        new_w = max(V22_MIN_WIDTH, min(V22_MAX_WIDTH, ((int(round(w * scale_x)) + 3) // 4) * 4))
        if new_w != w:
            interp = cv2.INTER_AREA if scale_x < 1.0 else cv2.INTER_CUBIC
            img = cv2.resize(img, (new_w, h), interpolation=interp)
            w = new_w

    # 2. Gentle slant shear (+/- 6 deg) or vertical shift (+/- 2px)
    if float(rng.random()) < 0.50:
        shear = float(rng.uniform(-0.10, 0.10))
        dy = float(rng.uniform(-2.0, 2.0))
        m = np.float32([[1.0, shear, -0.5 * h * shear], [0.0, 1.0, dy]])
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # 3. Careful stroke width / pen ink intensity variation (never erode thin hairlines)
    if float(rng.random()) < 0.35:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if float(rng.random()) < 0.65:
            img = cv2.dilate(img, k) * 0.96
        else:
            # Blend slight blur/contrast reduction rather than hard destructive erosion
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=0.55)

    gain = float(rng.uniform(0.84, 1.12))
    img = img * gain
    if float(rng.random()) < 0.45:
        noise = rng.normal(0.0, float(rng.uniform(0.01, 0.03)), size=img.shape).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)
    else:
        img = np.clip(img, 0.0, 1.0)

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def compute_v22_norm_stats(
    records: Sequence[V22SampleRecord],
    cache_root: Path = V22_CACHE_DIR,
    max_samples: int = 2000,
) -> tuple[float, float]:
    """Compute global channel mean & std strictly from training-split strips."""
    if not records:
        return 0.0, 1.0
    step = max(1, len(records) // max_samples)
    subset = records[::step][:max_samples]
    total_sum = 0.0
    total_sq = 0.0
    total_px = 0
    for rec in subset:
        arr = cv2.imread(str(cache_root / rec.image_rel_path), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            continue
        f = arr.astype(np.float64) / 255.0
        total_sum += float(f.sum())
        total_sq += float((f * f).sum())
        total_px += int(f.size)
    if total_px == 0:
        return 0.0, 1.0
    mean = total_sum / float(total_px)
    var = max(1e-4, total_sq / float(total_px) - mean * mean)
    return float(mean), float(math.sqrt(var))


class V22SequenceDataset(Dataset[dict[str, Any]]):
    """Cached H=64 dataset of variable-width handwriting strips with normalization stats."""

    def __init__(
        self,
        records: Sequence[V22SampleRecord],
        *,
        cache_root: Path = V22_CACHE_DIR,
        norm_mean: float = 0.0,
        norm_std: float = 1.0,
        augment: bool = False,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.records = list(records)
        self.cache_root = cache_root
        self.norm_mean = float(norm_mean)
        self.norm_std = max(float(norm_std), 1e-4)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        arr = cv2.imread(str(self.cache_root / rec.image_rel_path), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            arr = np.zeros((V22_IMAGE_HEIGHT, max(V22_MIN_WIDTH, rec.padded_width)), dtype=np.uint8)
        if self.augment:
            arr = augment_v22_strip_u8(arr, self.rng)
        encoded = encode_v22_text(rec.text)
        min_w = ctc_min_required_frames(encoded) * V22_CNN_STRIDE
        if arr.shape[1] < min_w:
            pad_extra = np.zeros((arr.shape[0], min_w - arr.shape[1]), dtype=np.uint8)
            arr = np.concatenate([arr, pad_extra], axis=1)
        valid_w = min(arr.shape[1], max(min_w, rec.valid_width))

        f = (arr.astype(np.float32) / 255.0 - self.norm_mean) / self.norm_std
        return {
            "image_hw": torch.from_numpy(f),  # [64, W]
            "valid_width": int(valid_w),
            "target": torch.tensor(encoded, dtype=torch.long),
            "text": rec.text,
            "sample_id": rec.sample_id,
            "dataset": rec.dataset,
        }


class V22WidthBucketBatchSampler(Sampler[list[int]]):
    """Yield dynamic batches grouped by strip width to minimize padding and CPU peak RAM."""

    BUCKET_BOUNDS: tuple[tuple[int, int], ...] = (
        (320, 32),
        (640, 24),
        (960, 16),
        (V22_MAX_WIDTH, 8),
    )

    def __init__(
        self,
        records: Sequence[V22SampleRecord],
        *,
        shuffle: bool = True,
        seed: int = DEFAULT_SEED,
        max_width_cap: int = V22_MAX_WIDTH,
        batch_scale: float = 1.0,
    ) -> None:
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.buckets: dict[int, list[int]] = {i: [] for i in range(len(self.BUCKET_BOUNDS))}
        for idx, rec in enumerate(records):
            if rec.padded_width > max_width_cap:
                continue
            for bi, (max_w, _) in enumerate(self.BUCKET_BOUNDS):
                if rec.padded_width <= max_w:
                    self.buckets[bi].append(idx)
                    break

        self.batches: list[list[int]] = []
        self._build_batches(batch_scale=batch_scale)
        self.batch_scale = float(batch_scale)

    def _build_batches(self, batch_scale: float = 1.0) -> None:
        rng = np.random.default_rng(self.seed + self.epoch)
        all_batches: list[list[int]] = []
        for bi, (_, base_bs) in enumerate(self.BUCKET_BOUNDS):
            idxs = list(self.buckets[bi])
            if not idxs:
                continue
            if self.shuffle:
                rng.shuffle(idxs)
            bs = max(1, int(round(base_bs * batch_scale)))
            for start in range(0, len(idxs), bs):
                all_batches.append(idxs[start : start + bs])
        if self.shuffle:
            order = rng.permutation(len(all_batches))
            all_batches = [all_batches[int(i)] for i in order]
        self.batches = all_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build_batches(batch_scale=self.batch_scale)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def v22_collate_fn(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-width [64, W] items into stride-aligned [B, 1, 64, W_max] batch tensors."""
    max_w = max(int(item["image_hw"].shape[1]) for item in batch)
    max_w = ((max_w + V22_CNN_STRIDE - 1) // V22_CNN_STRIDE) * V22_CNN_STRIDE
    max_w = max(V22_MIN_WIDTH, min(V22_MAX_WIDTH, max_w))

    b_size = len(batch)
    images = torch.zeros((b_size, 1, V22_IMAGE_HEIGHT, max_w), dtype=torch.float32)
    valid_widths = torch.zeros(b_size, dtype=torch.long)
    targets_list: list[torch.Tensor] = []
    target_lengths = torch.zeros(b_size, dtype=torch.long)
    texts: list[str] = []
    sample_ids: list[str] = []
    datasets: list[str] = []

    for i, item in enumerate(batch):
        hw = item["image_hw"]
        copy_w = min(max_w, hw.shape[1])
        images[i, 0, :, :copy_w] = hw[:, :copy_w]
        valid_widths[i] = min(max_w, max(item["valid_width"], copy_w))
        tgt = item["target"]
        targets_list.append(tgt)
        target_lengths[i] = len(tgt)
        texts.append(item["text"])
        sample_ids.append(item["sample_id"])
        datasets.append(item["dataset"])

    return {
        "images": images,
        "valid_widths": valid_widths,
        "targets": torch.cat(targets_list, dim=0) if targets_list else torch.empty(0, dtype=torch.long),
        "target_lengths": target_lengths,
        "texts": texts,
        "sample_ids": sample_ids,
        "datasets": datasets,
    }
