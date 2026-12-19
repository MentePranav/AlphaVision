"""Synthetic multi-word, alphanumeric, punctuation, and arbitrary-string sequence generator for AlphaVision 2.2."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from torchvision.datasets import EMNIST

from alphavision.config import DATA_DIR
from alphavision.data.synthetic_sequences import TEST_HELD_OUT_FONT_NAMES, TRAIN_FONT_NAMES
from alphavision.preprocessing.v22 import (
    PreprocessedV22Strip,
    extract_foreground_mask_v22,
    normalize_v22_strip,
)
from alphavision.v22_config import V22_CHARS, V22_MAX_WIDTH

V22_PUNCTUATION: str = ".,'\"?!-:;()"
V22_DIGITS: str = "0123456789"
V22_UPPER: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
V22_LOWER: str = "abcdefghijklmnopqrstuvwxyz"


def _emnist_byclass_index_to_char(idx: int) -> str | None:
    if 0 <= idx <= 9:
        return chr(ord("0") + idx)
    if 10 <= idx <= 35:
        return chr(ord("A") + (idx - 10))
    if 36 <= idx <= 61:
        return chr(ord("a") + (idx - 36))
    return None


def _draw_handwritten_punct(
    ch: str,
    rng: np.random.Generator,
    box_h: int = 44,
    thickness: int = 2,
) -> tuple[np.ndarray, str]:
    """Render natural variable punctuation glyphs matched to baseline x-height proportions.

    Returns (glyph_float_0_1 [h, w], baseline_anchor 'top'|'mid'|'bot'|'full').
    """
    w = max(14, int(round(box_h * 0.45)))
    canvas = np.zeros((box_h, w), dtype=np.uint8)
    cx = w // 2 + int(rng.integers(-1, 2))
    jitter = int(rng.integers(-2, 3))
    r = max(2, thickness)

    if ch == ".":
        cv2.circle(canvas, (cx, box_h - 8 + jitter // 2), r, 240, -1, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == ",":
        cy = box_h - 9 + jitter // 2
        cv2.circle(canvas, (cx, cy), r, 240, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (cx + 1, cy), (cx - 3, min(box_h - 2, cy + 8)), 230, max(1, r - 1), lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == "'":
        ty = 7 + jitter // 2
        cv2.line(canvas, (cx + 1, ty), (cx - 2, ty + 9), 240, r, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == '"':
        ty = 7 + jitter // 2
        cv2.line(canvas, (cx - 3, ty), (cx - 5, ty + 9), 240, max(1, r - 1), lineType=cv2.LINE_AA)
        cv2.line(canvas, (cx + 3, ty), (cx + 1, ty + 9), 240, max(1, r - 1), lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == "-":
        my = box_h // 2 + 2 + jitter // 2
        cv2.line(canvas, (3, my), (w - 4, my + int(rng.integers(-1, 2))), 240, r, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == ":":
        cv2.circle(canvas, (cx, box_h // 2 - 4), r, 240, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, box_h - 9), r, 240, -1, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == ";":
        cv2.circle(canvas, (cx, box_h // 2 - 4), r, 240, -1, lineType=cv2.LINE_AA)
        cy = box_h - 9
        cv2.circle(canvas, (cx, cy), r, 240, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (cx + 1, cy), (cx - 3, min(box_h - 2, cy + 7)), 230, max(1, r - 1), lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == "!":
        cv2.line(canvas, (cx, 6), (cx + int(rng.integers(-1, 2)), box_h - 15), 245, r, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, box_h - 8), r, 245, -1, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == "?":
        pts = np.array(
            [
                [cx - 5, 13],
                [cx - 2, 7],
                [cx + 4, 8],
                [cx + 5, 16],
                [cx, 23],
                [cx, box_h - 16],
            ],
            dtype=np.int32,
        )
        cv2.polylines(canvas, [pts], False, 245, r, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, box_h - 8), r, 245, -1, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    if ch == "(":
        pts = np.array([[cx + 4, 6], [cx - 2, 16], [cx - 3, box_h // 2], [cx - 2, box_h - 14], [cx + 4, box_h - 6]])
        cv2.polylines(canvas, [pts], False, 245, r, lineType=cv2.LINE_AA)
        return canvas.astype(np.float32) / 255.0, "full"
    # ")"
    pts = np.array([[cx - 4, 6], [cx + 2, 16], [cx + 3, box_h // 2], [cx + 2, box_h - 14], [cx - 4, box_h - 6]])
    cv2.polylines(canvas, [pts], False, 245, r, lineType=cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0, "full"


def discover_fonts_by_split(
    font_dir: Path | None = None,
) -> tuple[list[Path], list[Path]]:
    """Return disjoint (train_fonts, held_out_test_fonts) paths covering V22_CHARS."""
    root = font_dir or Path("C:/Windows/Fonts")
    if not root.exists():
        return [], []

    train_set = {name.lower() for name in TRAIN_FONT_NAMES}
    test_set = {name.lower() for name in TEST_HELD_OUT_FONT_NAMES}
    train_paths: list[Path] = []
    test_paths: list[Path] = []

    for fname in sorted(os.listdir(root)):
        low = fname.lower()
        if not (low.endswith(".ttf") or low.endswith(".otf")):
            continue
        p = root / fname
        if low in test_set:
            test_paths.append(p)
        elif low in train_set:
            train_paths.append(p)

    # Extra cursive/handwriting fallback fonts strictly assigned to train if installed
    for extra in ("segoepr.ttf", "segoesc.ttf", "arial.ttf", "georgia.ttf", "times.ttf", "calibri.ttf"):
        cand = root / extra
        if cand.exists() and extra.lower() not in test_set and cand not in train_paths:
            train_paths.append(cand)

    return train_paths, test_paths


@dataclass
class GeneratedV22Sample:
    strip_u8: np.ndarray  # [64, W] ink-intensity uint8 (0=bg, 255=ink)
    valid_width: int
    text: str
    source_tag: str


class V22SyntheticSequenceGenerator:
    """Procedural generator producing EMNIST+punctuation and font-disjoint v2.2 strips."""

    def __init__(
        self,
        *,
        split: str = "train",
        seed: int = 2201,
        emnist_root: Path | None = None,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be 'train', 'val', or 'test'; got {split!r}")
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.root = emnist_root or DATA_DIR
        self._byclass_pools: dict[str, list[np.ndarray]] | None = None

        train_fonts, test_fonts = discover_fonts_by_split()
        if split == "test":
            self.fonts = test_fonts if test_fonts else train_fonts
        else:
            self.fonts = train_fonts

    def _ensure_emnist_pools(self) -> dict[str, list[np.ndarray]]:
        if self._byclass_pools is not None:
            return self._byclass_pools

        is_train_source = self.split in ("train", "val")
        ds = EMNIST(root=str(self.root), split="byclass", train=is_train_source, download=False)
        pools: dict[str, list[np.ndarray]] = {ch: [] for ch in (V22_UPPER + V22_LOWER + V22_DIGITS)}

        # Partition EMNIST train=True indices cleanly between train (85%) and val (15%) with deterministic modulus
        data_np = ds.data.numpy()
        targets_np = ds.targets.numpy()
        max_per_char = 280 if self.split == "train" else 80

        perm = np.random.default_rng(4242 if is_train_source else 9999).permutation(len(targets_np))
        for raw_idx in perm:
            if is_train_source:
                is_val_slot = (int(raw_idx) % 20) < 3
                if self.split == "train" and is_val_slot:
                    continue
                if self.split == "val" and not is_val_slot:
                    continue
            ch = _emnist_byclass_index_to_char(int(targets_np[raw_idx]))
            if ch is None or len(pools[ch]) >= max_per_char:
                continue
            # Canonical upright EMNIST convention: transpose (W, H) -> (H, W)
            glyph = data_np[raw_idx].T.copy()
            pools[ch].append(glyph)
            if all(len(v) >= max_per_char for v in pools.values()):
                break

        self._byclass_pools = pools
        return pools

    def sample_text_prompt(self, mode: str | None = None, min_len: int = 3, max_len: int = 24) -> str:
        """Sample unbiased random, repetitive, alphanumeric, or punctuated character prompts."""
        chosen_mode = mode or self.rng.choice(
            ["arbitrary_random", "confusable_repeats", "alphanum_punct", "multi_word_mixed", "digits_codes"],
            p=[0.26, 0.22, 0.22, 0.18, 0.12],
        )

        if chosen_mode == "arbitrary_random":
            # Random case, digits, rare letters (Q, X, Z, K, J), optional word breaks
            length = int(self.rng.integers(max(3, min_len), min(14, max_len) + 1))
            alphabet = list(V22_UPPER * 2 + V22_LOWER * 2 + V22_DIGITS)
            chars = list(self.rng.choice(alphabet, size=length))
            if length >= 7 and float(self.rng.random()) < 0.45:
                sp = int(self.rng.integers(2, length - 2))
                chars[sp] = " "
            return "".join(chars)

        if chosen_mode == "confusable_repeats":
            # General curriculum targeting confusable clusters & repeated glyphs without hardcoding test inputs
            clusters = [
                "O", "D", "0", "Q", "G", "r", "h", "n", "m", "u", "v", "w",
                "t", "f", "l", "i", "j", "I", "1", "o", "c", "e", "a", "s", "z", "Z", "X", "P", "B", "b", "d", "p", "q",
            ]
            length = int(self.rng.integers(4, min(14, max_len) + 1))
            out: list[str] = []
            while len(out) < length:
                ch = str(self.rng.choice(clusters))
                out.append(ch)
                if len(out) < length and float(self.rng.random()) < 0.30:
                    out.append(ch)  # double letter frequency (ll, oo, nn, rr, tt)
            if len(out) >= 7 and float(self.rng.random()) < 0.40:
                sp = int(self.rng.integers(3, len(out) - 2))
                out[sp] = " "
            return "".join(out[:length])

        if chosen_mode == "digits_codes":
            patterns = [
                lambda: f"{''.join(self.rng.choice(list(V22_UPPER), size=int(self.rng.integers(1, 4))))}-{int(self.rng.integers(10, 999))}",
                lambda: f"{int(self.rng.integers(1, 999))}.{int(self.rng.integers(0, 99))}",
                lambda: f"{''.join(self.rng.choice(list(V22_UPPER + V22_LOWER), size=4))} {int(self.rng.integers(100, 9999))}",
                lambda: f"({int(self.rng.integers(10, 99))})-{int(self.rng.integers(100, 999))}",
            ]
            return patterns[int(self.rng.integers(0, len(patterns)))]()

        if chosen_mode == "alphanum_punct":
            # Random pseudo-words joined with contractions, hyphens, commas, or terminal punctuation
            n_words = int(self.rng.integers(2, 5))
            words: list[str] = []
            for wi in range(n_words):
                wlen = int(self.rng.integers(2, 8))
                letters = "".join(self.rng.choice(list(V22_UPPER + V22_LOWER * 3), size=wlen))
                if wlen >= 4 and float(self.rng.random()) < 0.30:
                    pos = int(self.rng.integers(1, wlen - 1))
                    letters = letters[:pos] + "'" + letters[pos:]
                if wi < n_words - 1 and float(self.rng.random()) < 0.25:
                    letters += str(self.rng.choice([",", "-", ":", ";"]))
                words.append(letters)
            text = " ".join(words)
            if float(self.rng.random()) < 0.60:
                text += str(self.rng.choice([".", "!", "?"]))
            return text[:max_len]

        # multi_word_mixed: longer natural-shaped character lines up to max_len (e.g. 20..56 chars)
        n_words = int(self.rng.integers(3, 8))
        words = []
        for _ in range(n_words):
            wlen = int(self.rng.integers(2, 9))
            first = str(self.rng.choice(list(V22_UPPER + V22_LOWER * 2)))
            rest = "".join(self.rng.choice(list(V22_LOWER * 4 + V22_DIGITS), size=wlen - 1))
            tok = first + rest
            if float(self.rng.random()) < 0.16:
                tok = '"' + tok + '"'
            words.append(tok)
        joined = " ".join(words)
        if float(self.rng.random()) < 0.50:
            joined += str(self.rng.choice([".", "!", "?", ", 2026"]))
        return joined[:max_len].strip()

    def render_emnist_sequence(self, text: str) -> GeneratedV22Sample | None:
        """Render a text string by composing EMNIST ByClass characters + procedural punctuation."""
        pools = self._ensure_emnist_pools()
        rng = self.rng
        glyph_imgs: list[tuple[np.ndarray, float]] = []
        base_box_h = int(rng.integers(42, 54))
        punct_thick = int(rng.integers(2, 4))

        for ch in text:
            if ch == " ":
                space_w = int(rng.integers(max(12, base_box_h // 4), max(20, base_box_h // 2)))
                glyph_imgs.append((np.zeros((base_box_h, space_w), dtype=np.float32), 0.0))
                continue

            if ch in pools and pools[ch]:
                raw_g = pools[ch][int(rng.integers(0, len(pools[ch])))]
                # Tight crop glyph then rescale respecting uppercase/ascender/descender height ratio
                ys, xs = np.nonzero(raw_g > 25)
                if xs.size < 3:
                    continue
                crop = raw_g[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1].astype(np.float32) / 255.0
                if ch.isupper() or ch.isdigit() or ch in "bdfhklt":
                    rel_h = float(rng.uniform(0.76, 0.90))
                    y_align = "top_base"
                elif ch in "gjpqy":
                    rel_h = float(rng.uniform(0.72, 0.88))
                    y_align = "descender"
                else:
                    rel_h = float(rng.uniform(0.50, 0.64))
                    y_align = "x_height"

                th = max(10, int(round(base_box_h * rel_h)))
                tw = max(4, int(round(crop.shape[1] * (float(th) / float(max(crop.shape[0], 1))))))
                resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA if th < crop.shape[0] else cv2.INTER_CUBIC)
                cell = np.zeros((base_box_h, tw + 2), dtype=np.float32)
                if y_align == "top_base":
                    y0 = max(1, base_box_h - 8 - th)
                elif y_align == "descender":
                    y0 = max(1, base_box_h - 2 - th)
                else:
                    y0 = max(1, base_box_h - 9 - th)
                y1 = min(base_box_h, y0 + th)
                cell[y0:y1, 1 : 1 + tw] = resized[: y1 - y0, :]
                glyph_imgs.append((cell, float(rng.uniform(-3.0, 3.0))))
            elif ch in V22_PUNCTUATION:
                p_cell, _ = _draw_handwritten_punct(ch, rng, box_h=base_box_h, thickness=punct_thick)
                ys, xs = np.nonzero(p_cell > 0.05)
                if xs.size > 0:
                    trimmed = p_cell[:, max(0, int(xs.min()) - 2) : min(p_cell.shape[1], int(xs.max()) + 3)]
                    glyph_imgs.append((trimmed, 0.0))

        if not glyph_imgs:
            return None

        # Assemble horizontally with natural spacing/overlap jitter + slight baseline wave
        spacing_mean = int(rng.integers(-1, 5))
        total_w = sum(g.shape[1] for g, _ in glyph_imgs) + max(0, (len(glyph_imgs) - 1) * max(0, spacing_mean)) + 28
        canvas_h = base_box_h + 24
        canvas = np.zeros((canvas_h, max(48, total_w)), dtype=np.float32)

        cursor_x = 12
        for g_img, y_jit in glyph_imgs:
            gw = g_img.shape[1]
            if cursor_x + gw >= canvas.shape[1] - 4:
                break
            y_off = int(np.clip(10 + y_jit + float(rng.uniform(-1.5, 1.5)), 1, canvas_h - g_img.shape[0] - 1))
            region = canvas[y_off : y_off + g_img.shape[0], cursor_x : cursor_x + gw]
            canvas[y_off : y_off + g_img.shape[0], cursor_x : cursor_x + gw] = np.maximum(region, g_img)
            step = gw + int(rng.integers(max(-2, spacing_mean - 2), spacing_mean + 3))
            cursor_x = max(cursor_x + 3, cursor_x + step)

        # Mild slant shear + Gaussian ink variation, then pass through canonical normalize_v22_strip
        if float(rng.random()) < 0.65:
            shear = float(rng.uniform(-0.14, 0.14))
            m = np.float32([[1.0, shear, 0.0], [0.0, 1.0, 0.0]])
            canvas = cv2.warpAffine(canvas, m, (canvas.shape[1], canvas_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        fg_soft = np.clip(canvas, 0.0, 1.0).astype(np.float32)
        fg_mask = extract_foreground_mask_v22(fg_soft)
        normed = normalize_v22_strip(fg_soft, fg_mask, apply_deskew=False)
        if normed.is_blank or normed.tensor_chw is None:
            return None
        strip_u8 = np.clip(normed.tensor_chw[0] * 255.0, 0, 255).astype(np.uint8)
        return GeneratedV22Sample(
            strip_u8=strip_u8,
            valid_width=normed.valid_width,
            text=text,
            source_tag=f"emnist_v22_{self.split}",
        )

    def render_font_sequence(self, text: str) -> GeneratedV22Sample | None:
        """Render natural varied-stroke handwriting font line using split-isolated TTF fonts."""
        if not self.fonts:
            return self.render_emnist_sequence(text)

        rng = self.rng
        font_path = self.fonts[int(rng.integers(0, len(self.fonts)))]
        font_size = int(rng.integers(34, 52))
        try:
            font = ImageFont.truetype(str(font_path), size=font_size)
        except OSError:
            return self.render_emnist_sequence(text)

        dummy = Image.new("L", (40, 40), color=255)
        d = ImageDraw.Draw(dummy)
        bbox = d.textbbox((0, 0), text, font=font)
        tw = max(32, bbox[2] - bbox[0] + 44)
        th = max(48, bbox[3] - bbox[1] + 44)
        tw = min(tw, V22_MAX_WIDTH * 2)

        bg_val = int(rng.integers(230, 253))
        fg_val = int(rng.integers(10, 65))
        img = Image.new("L", (tw, th), color=bg_val)
        draw = ImageDraw.Draw(img)
        draw.text((20 - bbox[0], 18 - bbox[1]), text, fill=fg_val, font=font)
        arr = np.asarray(img, dtype=np.float32)

        # Invert into ink intensity [0, 1] with mild contrast/thickness jitter
        fg_soft = np.clip((float(bg_val) - arr) / max(float(bg_val - fg_val), 25.0), 0.0, 1.0).astype(np.float32)
        if float(rng.random()) < 0.35:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            if float(rng.random()) < 0.55:
                fg_soft = cv2.dilate(fg_soft, k)
            else:
                fg_soft = cv2.erode(fg_soft, k)
        if float(rng.random()) < 0.45:
            fg_soft = cv2.GaussianBlur(fg_soft, (3, 3), sigmaX=float(rng.uniform(0.35, 0.75)))

        fg_mask = extract_foreground_mask_v22(fg_soft)
        normed = normalize_v22_strip(fg_soft, fg_mask, apply_deskew=False)
        if normed.is_blank or normed.tensor_chw is None:
            return None
        strip_u8 = np.clip(normed.tensor_chw[0] * 255.0, 0, 255).astype(np.uint8)
        return GeneratedV22Sample(
            strip_u8=strip_u8,
            valid_width=normed.valid_width,
            text=text,
            source_tag=f"font_{font_path.stem}_{self.split}",
        )

    def generate_sample(self, mode: str | None = None, max_len: int = 44) -> GeneratedV22Sample | None:
        text = self.sample_text_prompt(mode=mode, max_len=max_len)
        if not all(ch in V22_CHARS for ch in text) or not text.strip():
            return None
        # EMNIST covers arbitrary isolated letter combos/digits better; fonts cover multi-word joined cursive lines
        use_font = (len(text) > 16 or " " in text) and float(self.rng.random()) < 0.55
        if use_font:
            return self.render_font_sequence(text)
        return self.render_emnist_sequence(text)
