"""Unit tests for AlphaVision 2.2 vocabulary, explicit error handling, provenance, and split rules."""

from __future__ import annotations

import pytest

from alphavision.sequence_config import CTC_VOCAB
from alphavision.v22_config import (
    DEFAULT_CRNN_V22_CHECKPOINT_PATH,
    DEFAULT_CRNN_V22_CALIBRATION_PATH,
    SEQ_V22_DATA_DIR,
    V22_BLANK_INDEX,
    V22_CHARS,
    V22_CHAR_TO_INDEX,
    V22_DATASET_PROVENANCE,
    V22_INDEX_TO_CHAR,
    V22_NUM_CLASSES,
    V22_VOCAB,
    UnsupportedV22CharacterError,
    decode_v22_ctc_indices,
    encode_v22_text,
    find_unsupported_v22_chars,
    is_valid_v22_text,
)


def test_v22_vocabulary_mapping_and_preservation_of_v20() -> None:
    expected = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        ".,'\"?!-:;() "
    )
    assert V22_CHARS == expected
    assert len(V22_CHARS) == 74
    assert len(set(V22_CHARS)) == 74
    assert V22_VOCAB[V22_BLANK_INDEX] == "<blank>"
    assert V22_NUM_CLASSES == 75
    assert V22_BLANK_INDEX not in V22_CHAR_TO_INDEX.values()
    assert V22_BLANK_INDEX not in V22_INDEX_TO_CHAR

    # Bidirectional exact equivalence
    for ch, idx in V22_CHAR_TO_INDEX.items():
        assert V22_INDEX_TO_CHAR[idx] == ch
    for idx, ch in V22_INDEX_TO_CHAR.items():
        assert V22_CHAR_TO_INDEX[ch] == idx

    # Existing v2.0/v2.1 54-class vocabulary must remain completely untouched
    assert len(CTC_VOCAB) == 54
    # v2.2 artifacts must stay isolated
    assert DEFAULT_CRNN_V22_CHECKPOINT_PATH.name == "alphavision_crnn_v22.pt"
    assert DEFAULT_CRNN_V22_CALIBRATION_PATH.name == "crnn_calibration_v22.json"
    assert SEQ_V22_DATA_DIR.name == "sequences_v22"


@pytest.mark.parametrize(
    "sample",
    [
        "QXMPZ",
        "aBcDe",
        "lloo rnvv",
        "xQzPm",
        "Hello, World!",
        "Alpha Vision 2.2",
        "Room 101",
        "don't stop",
        "A-B-C",
        '(test): "quoted"; 12-34?',
    ],
)
def test_v22_encode_decode_preserves_case_digits_punctuation_and_repeats(sample: str) -> None:
    assert is_valid_v22_text(sample) is True
    assert find_unsupported_v22_chars(sample) == ()

    ids = encode_v22_text(sample)
    # Build synthetic CTC path inserting blank between any repeated consecutive token
    ctc_frames: list[int] = [V22_BLANK_INDEX]
    prev = None
    for tok in ids:
        if tok == prev:
            ctc_frames.append(V22_BLANK_INDEX)
        ctc_frames.extend([tok, tok])
        prev = tok
    ctc_frames.append(V22_BLANK_INDEX)

    decoded = decode_v22_ctc_indices(ctc_frames)
    assert decoded == sample


def test_v22_unsupported_characters_raise_explicitly_without_silent_removal() -> None:
    assert is_valid_v22_text("   ") is False
    assert is_valid_v22_text("100%") is False
    assert find_unsupported_v22_chars("a+b=100% #1") == ("+", "=", "%", "#")

    with pytest.raises(UnsupportedV22CharacterError) as exc_info:
        encode_v22_text("Cost: $50 & 10%!")
    err = exc_info.value
    assert "$" in err.unsupported_chars
    assert "&" in err.unsupported_chars
    assert "%" in err.unsupported_chars
    assert "AlphaVision 2.2 vocabulary" in str(err)


def test_v22_dataset_provenance_licensing_constraints() -> None:
    gnhk = V22_DATASET_PROVENANCE["gnhk"]
    assert gnhk.license_name == "CC BY 4.0"
    assert gnhk.commercial_permitted is True
    assert "Lee" in gnhk.attribution_notice

    iam = V22_DATASET_PROVENANCE["iam_line"]
    assert iam.commercial_permitted is False
    assert "Non-Commercial" in iam.license_name
    assert "RWTH" in iam.display_name
    assert "Aachen" in iam.split_integrity
    assert "priyank-m/IAM_words" in iam.split_integrity
