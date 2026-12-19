"""Unbiased synthetic handwritten word and arbitrary letter-sequence generators."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from torchvision.datasets import EMNIST

from alphavision.config import DATA_DIR
from alphavision.data.dataset import fix_emnist_orientation
from alphavision.preprocessing.sequence import preprocess_sequence_image
from alphavision.sequence_config import (
    LOWER_LETTERS,
    SEQ_CNN_STRIDE,
    SEQ_IMAGE_HEIGHT,
    SEQ_MAX_WIDTH,
    SEQ_MIN_WIDTH,
    SequencePreprocessProfile,
    UPPER_LETTERS,
    V20_PREPROCESS_PROFILE,
    get_preprocess_profile,
)

ALL_LETTERS: tuple[str, ...] = UPPER_LETTERS + LOWER_LETTERS
RARE_UPPER_LETTERS: tuple[str, ...] = tuple("ODQZXKBGJUVWYF")
EXPANDED_CONFUSABLE_CHUNKS: tuple[str, ...] = (
    "ll",
    "oo",
    "lloo",
    "rn",
    "vv",
    "rnvv",
    "cl",
    "Il",
    "lI",
    "aA",
    "xQz",
    "mm",
    "nn",
    "ss",
    "zz",
    "tr",
    "dr",
    "pr",
    "br",
    "cr",
    "gr",
    "fr",
    "tt",
    "ti",
    "it",
    "nt",
    "st",
    "lt",
)


def estimate_stroke_radius(img_u8: np.ndarray, thresh: int = 40) -> float:
    """Estimate 75th-percentile half-stroke width in pixels on a bright-on-dark image."""
    mask = (img_u8 > thresh).astype(np.uint8)
    if not np.any(mask):
        return 0.0
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    vals = dist[mask > 0]
    return float(np.percentile(vals, 75)) if vals.size > 0 else 0.0

# Case-height & baseline layout categories for realistic EMNIST ByClass composition
ASCENDER_LOWER = frozenset("bdfhklti")
DESCENDER_LOWER = frozenset("gjpqy")
CONFUSABLE_CHUNKS: tuple[str, ...] = (
    "ll",
    "oo",
    "lloo",
    "rn",
    "vv",
    "rnvv",
    "cl",
    "Il",
    "lI",
    "aA",
    "xQz",
    "mm",
    "nn",
    "ss",
    "zz",
)
ENGLISH_SEED_WORDS: tuple[str, ...] = (
    "the",
    "and",
    "hello",
    "world",
    "alpha",
    "vision",
    "hand",
    "write",
    "letter",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "lazy",
    "dog",
    "book",
    "keeper",
    "python",
    "neural",
    "network",
    "sequence",
    "model",
    "bright",
    "paper",
    "shadow",
    "quiet",
    "jazz",
    "sphinx",
    "quartz",
    "glyph",
    "water",
    "river",
    "house",
    "street",
    "family",
    "friend",
    "office",
    "system",
    "random",
    "string",
    "phrase",
    "short",
    "word",
    "words",
)

TRAIN_FONT_NAMES: tuple[str, ...] = (
    "segoesc.ttf",
    "segoepr.ttf",
    "Inkfree.ttf",
    "BRADHITC.TTF",
    "FRSCRIPT.TTF",
    "comic.ttf",
    "arial.ttf",
)
TEST_HELD_OUT_FONT_NAMES: tuple[str, ...] = (
    "PRISTINA.TTF",
    "mvboli.ttf",
)


def discover_fonts(names: Sequence[str]) -> list[Path]:
    """Locate available TTF fonts in standard Windows Fonts directory."""
    font_dir = Path(r"C:\Windows\Fonts")
    if not font_dir.exists():
        return []
    found: list[Path] = []
    for name in names:
        p = font_dir / name
        if p.exists():
            found.append(p)
    return found


def sample_unbiased_text(
    rng: np.random.Generator,
    mode: str = "mixed",
    min_len: int = 1,
    max_len: int = 14,
    profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
) -> str:
    """Sample arbitrary strings, multi-word phrases, confusables, or words without dictionary bias."""
    active_profile = (
        get_preprocess_profile(profile) if isinstance(profile, str) else profile
    )
    is_v21 = active_profile.name != "v20"

    if mode == "random":
        roll = float(rng.random())
        if roll < 0.25:
            # Uniform mixed-case arbitrary sequence (e.g., xQzPm, aBcDe)
            length = int(rng.integers(max(2, min_len), min(max_len, 12) + 1))
            return "".join(rng.choice(ALL_LETTERS, size=length))
        if roll < 0.47:
            # Uppercase arbitrary sequence, boosting rarer uppercase glyphs in v21 without bias
            length = int(rng.integers(max(2, min_len), min(max_len, 10) + 1))
            if is_v21 and rng.random() < 0.35:
                chars = [
                    str(rng.choice(RARE_UPPER_LETTERS if rng.random() < 0.45 else UPPER_LETTERS))
                    for _ in range(length)
                ]
                return "".join(chars)
            return "".join(rng.choice(UPPER_LETTERS, size=length))
        if roll < 0.67:
            # Uniform lowercase arbitrary sequence
            length = int(rng.integers(max(2, min_len), min(max_len, 11) + 1))
            return "".join(rng.choice(LOWER_LETTERS, size=length))
        if roll < 0.83:
            # Two arbitrary short strings separated by space
            w1_len = int(rng.integers(2, 6))
            w2_len = int(rng.integers(2, 6))
            pool = ALL_LETTERS if rng.random() < 0.6 else UPPER_LETTERS
            w1 = "".join(rng.choice(pool, size=w1_len))
            w2 = "".join(rng.choice(pool, size=w2_len))
            return f"{w1} {w2}"
        # Confusable / tight ligature bigram pattern embedded in random string
        chunk_pool = EXPANDED_CONFUSABLE_CHUNKS if is_v21 else CONFUSABLE_CHUNKS
        chunk = str(rng.choice(chunk_pool))
        prefix = "".join(rng.choice(ALL_LETTERS, size=int(rng.integers(0, 3))))
        suffix = "".join(rng.choice(ALL_LETTERS, size=int(rng.integers(0, 3))))
        return f"{prefix}{chunk}{suffix}"

    if mode == "words":
        n_words = 1 if rng.random() < 0.55 else 2
        words = []
        upper_p = 0.40 if is_v21 else 0.25
        cap_p = 0.70 if is_v21 else 0.55
        for _ in range(n_words):
            w = str(rng.choice(ENGLISH_SEED_WORDS))
            c_roll = float(rng.random())
            if c_roll < upper_p:
                w = w.upper()
            elif c_roll < cap_p:
                w = w.capitalize()
            words.append(w)
        return " ".join(words)

    # Default mixed curriculum: random strings dominate to prevent dictionary memorization
    random_p = 0.75 if is_v21 else 0.70
    sub_mode = "random" if rng.random() < random_p else "words"
    return sample_unbiased_text(
        rng,
        mode=sub_mode,
        min_len=min_len,
        max_len=max_len,
        profile=active_profile,
    )


def _apply_elastic_and_affine(
    img: np.ndarray,
    rng: np.random.Generator,
    apply_elastic: bool = True,
    profile: SequencePreprocessProfile = V20_PREPROCESS_PROFILE,
) -> np.ndarray:
    """Apply handwriting slant, rotation, thickness variation, and topology-safe elastic warp."""
    h, w = img.shape
    out = img.copy()
    is_v21 = profile.name != "v20"

    # Mild affine slant & rotation
    max_ang = 3.5 if is_v21 else 4.5
    max_shear = 0.12 if is_v21 else 0.18
    angle = float(rng.uniform(-max_ang, max_ang))
    shear = float(rng.uniform(-max_shear, max_shear))
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    mat[0, 1] += shear
    out = cv2.warpAffine(
        out,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    if apply_elastic and w >= 24 and h >= 24 and float(rng.random()) < 0.65:
        alpha = float(rng.uniform(0.7, 1.7)) if is_v21 else float(rng.uniform(1.5, 3.2))
        sigma = float(rng.uniform(5.5, 8.0)) if is_v21 else float(rng.uniform(4.5, 7.0))
        dx = cv2.GaussianBlur(
            rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32),
            (0, 0),
            sigmaX=sigma,
        ) * alpha
        dy = cv2.GaussianBlur(
            rng.uniform(-1.0, 1.0, size=(h, w)).astype(np.float32),
            (0, 0),
            sigmaX=sigma,
        ) * alpha
        grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
        out = cv2.remap(
            out,
            grid_x + dx,
            grid_y + dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    morph_roll = float(rng.random())
    if morph_roll < 0.22:
        k = int(rng.choice([2, 3]))
        out = cv2.dilate(out, np.ones((k, k), dtype=np.uint8), iterations=1)
    elif morph_roll < 0.37:
        if not is_v21 or estimate_stroke_radius(out) >= 2.2:
            out = cv2.erode(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
        else:
            # Soft contrast reduction models faint hairlines without breaking thin crossbars/hooks
            gain = float(rng.uniform(0.68, 0.96))
            out = np.clip(out.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

    return out


def _finalize_strip(
    fg_canvas: np.ndarray,
    target_height: int = SEQ_IMAGE_HEIGHT,
    min_width: int = SEQ_MIN_WIDTH,
    max_width: int | None = None,
    profile: SequencePreprocessProfile = V20_PREPROCESS_PROFILE,
) -> tuple[np.ndarray, int]:
    """Crop tight, scale to height=48 applying profile horiz_scale, and right-pad to multiple of 4."""
    eff_max_w = int(max_width) if max_width is not None else int(profile.max_width)
    ys, xs = np.where(fg_canvas > 12)
    if len(xs) == 0:
        blank = np.zeros((target_height, min_width), dtype=np.uint8)
        return blank, min_width

    crop = fg_canvas[
        int(ys.min()) : int(ys.max()) + 1,
        int(xs.min()) : int(xs.max()) + 1,
    ].astype(np.float32)

    ch, cw = crop.shape
    inner_h = 40
    scale = float(inner_h) / float(max(1, ch))
    new_w = max(4, int(round(cw * scale * float(profile.horiz_scale))))
    new_h = inner_h
    side_pad = 8
    max_content_w = eff_max_w - 2 * side_pad
    if new_w > max_content_w:
        shrink = float(max_content_w) / float(new_w)
        new_w = max_content_w
        new_h = max(8, int(round(new_h * shrink)))
        scale *= shrink

    interp = cv2.INTER_AREA if (scale * float(profile.horiz_scale) < 1.0) else cv2.INTER_LINEAR
    if scale >= 1.0:
        interp = cv2.INTER_CUBIC
    resized = np.clip(cv2.resize(crop, (new_w, new_h), interpolation=interp), 0.0, 255.0)
    peak = float(resized.max())
    if peak > 0.0:
        resized = np.clip(resized * (255.0 / peak), 0.0, 255.0)

    valid_width = min(eff_max_w, new_w + 2 * side_pad)
    padded_width = max(min_width, int(math.ceil(valid_width / float(SEQ_CNN_STRIDE))) * SEQ_CNN_STRIDE)
    padded_width = min(eff_max_w, padded_width)
    valid_width = min(valid_width, padded_width)

    strip = np.zeros((target_height, padded_width), dtype=np.float32)
    sy = (target_height - new_h) // 2
    sx = min(side_pad, max(0, (padded_width - new_w) // 2))
    pw = min(new_w, padded_width - sx)
    strip[sy : sy + new_h, sx : sx + pw] = resized[:, :pw]
    return np.clip(np.round(strip), 0, 255).astype(np.uint8), valid_width


class EMNISTByClassSequenceComposer:
    """Compose variable-length case-sensitive letter sequences from real EMNIST ByClass glyphs."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        split: str = "train",
        download: bool = False,
        val_fraction: float = 0.12,
        seed: int = 42,
        profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}.")
        self.split = split
        self.profile = (
            get_preprocess_profile(profile) if isinstance(profile, str) else profile
        )

        use_train_split = split in {"train", "val"}
        ds = EMNIST(root=str(data_dir), split="byclass", train=use_train_split, download=download)
        raw_images = fix_emnist_orientation(ds.data.numpy()).astype(np.uint8)
        raw_targets = ds.targets.numpy()
        split_rng = np.random.default_rng(seed)

        # EMNIST ByClass classes: 0..9 digits, 10..35 A..Z, 36..61 a..z
        self.glyphs_by_char: dict[str, np.ndarray] = {}
        char_specs = [(ch, 10 + idx) for idx, ch in enumerate(UPPER_LETTERS)] + [
            (ch, 36 + idx) for idx, ch in enumerate(LOWER_LETTERS)
        ]
        for ch, class_id in char_specs:
            pool = raw_images[raw_targets == class_id]
            if split == "test":
                self.glyphs_by_char[ch] = pool
                continue
            perm = split_rng.permutation(len(pool))
            n_val = max(1, int(round(len(pool) * val_fraction)))
            chosen = perm[:-n_val] if split == "train" else perm[-n_val:]
            self.glyphs_by_char[ch] = pool[chosen]

    def render_sequence(
        self,
        text: str,
        rng: np.random.Generator,
        allow_overlap: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Compose a bright-on-dark (48, padded_width) image strip for text."""
        is_v21_train = (self.profile.name != "v20") and (self.split != "test")
        baseline_y = 44
        canvas_h = 72
        # Pre-allocate generous width before tight crop
        canvas_w = max(120, len(text) * 34 + 40)
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)

        cursor_x = 12
        for ch in text:
            if ch == " ":
                space_lo, space_hi = (10, 26) if is_v21_train else (14, 28)
                cursor_x += int(rng.integers(space_lo, space_hi))
                continue

            pool = self.glyphs_by_char.get(ch)
            if pool is None or len(pool) == 0:
                continue
            glyph_raw = pool[int(rng.integers(0, len(pool)))]
            ys, xs = np.where(glyph_raw > 25)
            if len(xs) == 0:
                continue
            g_crop = glyph_raw[
                int(ys.min()) : int(ys.max()) + 1,
                int(xs.min()) : int(xs.max()) + 1,
            ].astype(np.float32)

            gh, gw = g_crop.shape
            # Enforce realistic relative case & ascender/descender proportions
            if ch in UPPER_LETTERS:
                target_h = int(rng.integers(26, 33))
                y_shift = 0
            elif ch in ASCENDER_LOWER:
                target_h = int(rng.integers(25, 31))
                y_shift = int(rng.integers(0, 3)) if ch == "j" else 0
            elif ch in DESCENDER_LOWER:
                target_h = int(rng.integers(22, 27))
                y_shift = int(rng.integers(5, 9))
            else:
                target_h = int(rng.integers(16, 22))
                y_shift = 0

            scale = float(target_h) / float(max(1, gh))
            aspect_x = float(rng.uniform(0.80, 1.22)) if is_v21_train else 1.0
            new_w = max(3, int(round(gw * scale * aspect_x)))
            new_h = max(4, target_h)
            resized = cv2.resize(g_crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            y_top = int(np.clip(baseline_y - new_h + y_shift + int(rng.integers(-2, 3)), 2, canvas_h - new_h - 2))
            if cursor_x + new_w + 12 >= canvas_w:
                extra = np.zeros((canvas_h, new_w + 64), dtype=np.float32)
                canvas = np.concatenate([canvas, extra], axis=1)
                canvas_w = canvas.shape[1]

            patch = canvas[y_top : y_top + new_h, cursor_x : cursor_x + new_w]
            canvas[y_top : y_top + new_h, cursor_x : cursor_x + new_w] = np.maximum(patch, resized)

            # Optional ligature bridge / tight spacing for adjacent non-space letters
            overlap_p = 0.42 if is_v21_train else 0.25
            if allow_overlap and rng.random() < overlap_p:
                gap = int(rng.integers(-3, 2))
            else:
                gap = int(rng.integers(0, 6) if is_v21_train else rng.integers(1, 7))
            cursor_x += max(2, new_w + gap)

        canvas_u8 = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
        canvas_u8 = _apply_elastic_and_affine(
            canvas_u8, rng, apply_elastic=True, profile=self.profile
        )
        return _finalize_strip(canvas_u8, profile=self.profile)


class CursiveFontSequenceRenderer:
    """Render connected cursive and print sequences with realistic handwriting fonts and warp."""

    def __init__(
        self,
        split: str = "train",
        profile: SequencePreprocessProfile | str = V20_PREPROCESS_PROFILE,
    ) -> None:
        self.split = split
        self.profile = (
            get_preprocess_profile(profile) if isinstance(profile, str) else profile
        )
        if split == "test":
            self.fonts = discover_fonts(TEST_HELD_OUT_FONT_NAMES)
            if not self.fonts:
                self.fonts = discover_fonts(TRAIN_FONT_NAMES)
        else:
            self.fonts = discover_fonts(TRAIN_FONT_NAMES)

    def render_raw_canvas(
        self,
        text: str,
        rng: np.random.Generator,
        dark_on_light: bool = True,
        font_size: int | None = None,
    ) -> Image.Image:
        """Render a raw unnormalized RGB handwriting image for end-to-end pipeline comparison."""
        fsize = int(font_size) if font_size is not None else int(rng.integers(38, 56))
        est_w = max(180, len(text) * int(fsize * 0.95) + 80)
        est_h = int(fsize * 2.4)
        bg = int(rng.integers(242, 256)) if dark_on_light else int(rng.integers(8, 26))
        ink = int(rng.integers(5, 35)) if dark_on_light else int(rng.integers(220, 255))

        if self.fonts:
            font_path = self.fonts[int(rng.integers(0, len(self.fonts)))]
            pil = Image.new("L", (est_w, est_h), color=bg)
            draw = ImageDraw.Draw(pil)
            font = ImageFont.truetype(str(font_path), fsize)
            stroke_w = int(rng.choice([0, 0, 1, 2])) if self.profile.name != "v20" else int(rng.integers(0, 3))
            draw.text(
                (28, est_h // 2),
                text,
                fill=ink,
                font=font,
                anchor="lm",
                stroke_width=stroke_w,
                stroke_fill=ink,
            )
            return pil.convert("RGB")

        arr = np.full((est_h, est_w), bg, dtype=np.uint8)
        cv2.putText(
            arr,
            text,
            (24, int(est_h * 0.65)),
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            fsize / 36.0,
            ink,
            thickness=int(rng.integers(2, 4)),
            lineType=cv2.LINE_AA,
        )
        return Image.fromarray(arr, mode="L").convert("RGB")

    def render_sequence(
        self,
        text: str,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, int]:
        """Render a bright-on-dark (48, padded_width) image strip for text."""
        is_v21_train = (self.profile.name != "v20") and (self.split != "test")
        font_size = int(rng.integers(32, 64)) if is_v21_train else int(rng.integers(38, 56))
        est_w = max(140, len(text) * int(font_size * 0.9) + 64)
        est_h = int(font_size * 2.2)

        # In v21 train, pass 22% of samples directly through v21 preprocessing for canvas realism
        if is_v21_train and float(rng.random()) < 0.22:
            raw_canvas = self.render_raw_canvas(
                text,
                rng,
                dark_on_light=bool(rng.random() < 0.8),
                font_size=font_size,
            )
            prep = preprocess_sequence_image(raw_canvas, profile=self.profile)
            if prep.normalized_strip is not None and not prep.is_blank and prep.diagnostics is not None:
                return prep.normalized_strip, prep.diagnostics.valid_width

        if self.fonts:
            font_path = self.fonts[int(rng.integers(0, len(self.fonts)))]
            pil = Image.new("L", (est_w, est_h), color=0)
            draw = ImageDraw.Draw(pil)
            font = ImageFont.truetype(str(font_path), font_size)
            stroke_w = int(rng.choice([0, 0, 1, 2])) if is_v21_train else int(rng.integers(0, 3))
            draw.text(
                (20, est_h // 2),
                text,
                fill=255,
                font=font,
                anchor="lm",
                stroke_width=stroke_w,
                stroke_fill=255,
            )
            arr = np.asarray(pil, dtype=np.uint8)
        else:
            arr = np.zeros((est_h, est_w), dtype=np.uint8)
            cv2.putText(
                arr,
                text,
                (16, int(est_h * 0.65)),
                cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                font_size / 36.0,
                255,
                thickness=int(rng.integers(2, 4)),
                lineType=cv2.LINE_AA,
            )

        arr = _apply_elastic_and_affine(arr, rng, apply_elastic=True, profile=self.profile)
        return _finalize_strip(arr, profile=self.profile)
