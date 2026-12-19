"""Edit-distance, CER, SER, and case-insensitive metrics for AlphaVision 2.0 sequences."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np


def align_character_confusion_pairs(
    pred: str,
    target: str,
) -> list[tuple[str | None, str | None]]:
    """Align pred to target via minimal-edit DP returning (pred_char, target_char) pairs."""
    n, m = len(pred), len(target)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ch_p = pred[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ch_p == target[j - 1] else 1
            row[j] = min(row[j - 1] + 1, prev_row[j] + 1, prev_row[j - 1] + cost)

    pairs: list[tuple[str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if pred[i - 1] == target[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                pairs.append((pred[i - 1], target[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((pred[i - 1], None))
            i -= 1
        elif j > 0:
            pairs.append((None, target[j - 1]))
            j -= 1
        else:
            pairs.append((pred[i - 1], None))
            i -= 1
    pairs.reverse()
    return pairs


def summarize_targeted_confusions(
    predictions: Sequence[str],
    targets: Sequence[str],
) -> dict[str, Any]:
    """Compute O/D, r/h, and t accuracy, deletion rate, and top character confusions."""
    target_counts = Counter()
    match_counts = Counter()
    del_counts = Counter()
    sub_matrix: dict[str, Counter] = defaultdict(Counter)

    for pred, tgt in zip(predictions, targets):
        for p_ch, t_ch in align_character_confusion_pairs(pred, tgt):
            if t_ch is not None:
                target_counts[t_ch] += 1
            if p_ch is not None and t_ch is not None:
                if p_ch == t_ch:
                    match_counts[t_ch] += 1
                else:
                    sub_matrix[t_ch][p_ch] += 1
            elif p_ch is None and t_ch is not None:
                del_counts[t_ch] += 1
                sub_matrix[t_ch]["<DEL>"] += 1

    def _stats(ch: str) -> dict[str, Any]:
        tot = int(target_counts[ch])
        ok = int(match_counts[ch])
        dels = int(del_counts[ch])
        return {
            "total": tot,
            "correct": ok,
            "accuracy": round(ok / tot, 4) if tot else None,
            "deletions": dels,
            "deletion_rate": round(dels / tot, 4) if tot else None,
            "top_confusions": dict(sub_matrix[ch].most_common(6)),
        }

    return {
        "O": _stats("O"),
        "D": _stats("D"),
        "r": _stats("r"),
        "h": _stats("h"),
        "t": _stats("t"),
        "O_as_D": int(sub_matrix["O"]["D"]),
        "D_as_O": int(sub_matrix["D"]["O"]),
        "r_as_h": int(sub_matrix["r"]["h"]),
        "h_as_r": int(sub_matrix["h"]["r"]),
        "t_as_l": int(sub_matrix["t"]["l"]),
        "t_as_T": int(sub_matrix["t"]["T"]),
    }


def align_predicted_characters(pred: str, target: str) -> list[int]:
    """Align pred to target via minimal-edit DP and return 1/0 correctness per pred character."""
    n, m = len(pred), len(target)
    if n == 0:
        return []
    if m == 0:
        return [0] * n

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        ch_p = pred[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ch_p == target[j - 1] else 1
            row[j] = min(row[j - 1] + 1, prev_row[j] + 1, prev_row[j - 1] + cost)

    correctness = [0] * n
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub_cost = 0 if pred[i - 1] == target[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost:
                correctness[i - 1] = 1 if sub_cost == 0 else 0
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            correctness[i - 1] = 0
            i -= 1
        elif j > 0:
            j -= 1
        else:
            correctness[i - 1] = 0
            i -= 1
    return correctness


def compute_binary_calibration_metrics(
    confidences: Sequence[float] | np.ndarray,
    correct_labels: Sequence[int] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, Brier score, and binary NLL for confidence estimates vs accuracy."""
    confs = np.asarray(confidences, dtype=np.float64)
    labels = np.asarray(correct_labels, dtype=np.float64)
    total = int(confs.size)
    if total == 0:
        return {
            "count": 0,
            "ece": 0.0,
            "mce": 0.0,
            "brier": 0.0,
            "nll": 0.0,
            "mean_confidence": 0.0,
            "empirical_accuracy": 0.0,
            "bins": [],
        }

    clipped = np.clip(confs, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean(np.square(clipped - labels)))
    nll = float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(np.count_nonzero(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(confs[mask]))
        avg_acc = float(np.mean(labels[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (float(cnt) / float(total)) * gap
        mce = max(mce, gap)
        bins_out.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": cnt,
                "avg_confidence": avg_conf,
                "empirical_accuracy": avg_acc,
                "abs_gap": gap,
            }
        )

    return {
        "count": total,
        "ece": float(ece),
        "mce": float(mce),
        "brier": brier,
        "nll": nll,
        "mean_confidence": float(np.mean(confs)),
        "empirical_accuracy": float(np.mean(labels)),
        "bins": bins_out,
    }


def levenshtein_distance(pred: str, target: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if pred == target:
        return 0
    n, m = len(pred), len(target)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        pred, target = target, pred
        n, m = m, n

    prev = list(range(m + 1))
    for i, ch_p in enumerate(pred, start=1):
        cur = [i]
        for j, ch_t in enumerate(target, start=1):
            cost = 0 if ch_p == ch_t else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def compute_sequence_metrics(
    predictions: Sequence[str],
    targets: Sequence[str],
) -> dict[str, float | int]:
    """Compute exact and case-insensitive CER, SER, and sequence accuracy."""
    if len(predictions) != len(targets):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets."
        )
    total = len(targets)
    if total == 0:
        return {
            "total_samples": 0,
            "total_target_chars": 0,
            "total_char_edits": 0,
            "exact_matches": 0,
            "cer": 0.0,
            "ser": 0.0,
            "seq_accuracy": 0.0,
            "case_insensitive_cer": 0.0,
            "case_insensitive_ser": 0.0,
            "case_insensitive_seq_accuracy": 0.0,
        }

    total_chars = 0
    total_edits = 0
    exact_matches = 0
    ci_edits = 0
    ci_exact = 0

    for pred, tgt in zip(predictions, targets):
        total_chars += len(tgt)
        total_edits += levenshtein_distance(pred, tgt)
        if pred == tgt:
            exact_matches += 1
        pred_l, tgt_l = pred.lower(), tgt.lower()
        ci_edits += levenshtein_distance(pred_l, tgt_l)
        if pred_l == tgt_l:
            ci_exact += 1

    denom_chars = max(1, total_chars)
    cer = float(total_edits) / float(denom_chars)
    ser = 1.0 - (float(exact_matches) / float(total))
    ci_cer = float(ci_edits) / float(denom_chars)
    ci_ser = 1.0 - (float(ci_exact) / float(total))

    return {
        "total_samples": int(total),
        "total_target_chars": int(total_chars),
        "total_char_edits": int(total_edits),
        "exact_matches": int(exact_matches),
        "cer": cer,
        "ser": ser,
        "seq_accuracy": 1.0 - ser,
        "case_insensitive_cer": ci_cer,
        "case_insensitive_ser": ci_ser,
        "case_insensitive_seq_accuracy": 1.0 - ci_ser,
    }
