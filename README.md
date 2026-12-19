# AlphaVision — Handwritten English Alphabet Recognition

AlphaVision is a PyTorch CNN and Streamlit application for classifying single handwritten English alphabet letters (`A–Z`, 26 classes) from uploaded images or an interactive mouse/touch drawing canvas. It includes an empirically calibrated confidence pipeline (temperature scaling) and a multi-signal rejection gate that detects blank, ambiguous, multi-character, and out-of-distribution (OOD) inputs rather than forcing confident wrong guesses.

---

## Project Structure

```text
AlphaVision/
├── app.py                              # Streamlit web application entry point
├── pyproject.toml                      # Package metadata and pytest configuration
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Project guide, metrics, and instructions
├── artifacts/                          # Saved weights, calibration config, metrics, plots
│   ├── alphavision_cnn.pt              # Trained CNN weights + normalization + class prototypes
│   ├── calibration.json                # Fitted temperature + validation-driven rejection thresholds
│   ├── evaluation_report.json          # Independent test + generalization stress-test metrics
│   ├── training_history.json           # Epoch-by-epoch training/validation metrics
│   ├── training_curves.png             # Loss and accuracy curves
│   ├── calibration_and_rejection.png   # Reliability diagram, risk-coverage, OOD similarity
│   └── confusion_matrix.png            # 26-class test confusion matrix
├── src/alphavision/
│   ├── config.py                       # Paths, constants, 26-class mapping, TrainingConfig
│   ├── data/
│   │   ├── dataset.py                  # EMNIST Letters loader, transpose orientation fix, stratified splits
│   │   └── transforms.py               # Train-only affine/stroke augmentations & eval transform
│   ├── preprocessing/
│   │   └── pipeline.py                 # PNG/JPG/JPEG I/O, RGBA handling, polarity, Otsu crop,
│   │                                   # thin-stroke normalization, 24x24-in-28x28 COM centering
│   ├── models/
│   │   └── cnn.py                      # AlphaVisionCNN (residual blocks + 2x2 quadrant pooling)
│   ├── training/
│   │   ├── train.py                    # Reproducible training script + prototype extraction
│   │   └── calibrate.py                # Temperature scaling & validation threshold experiments
│   ├── evaluation/
│   │   └── evaluate.py                 # Untouched test evaluation + generalization stress tests
│   ├── inference/
│   │   └── predictor.py                # Standalone predictor loading saved weights & calibration
│   └── ui/
│       ├── canvas.py                   # Pointer-aware HTML5 canvas (mouse, touch, stylus)
│       └── components.py               # Probability chart, diagnostics, metrics views
└── tests/
    ├── conftest.py
    ├── helpers.py
    ├── test_dataset_and_labels.py      # EMNIST orientation, 1-indexed->A-Z mapping, zero leakage
    ├── test_preprocessing.py           # Formats, polarity, aspect ratio, blank & invalid inputs
    ├── test_model_and_inference.py     # Model loading, calibrated scoring, OOD/blank rejection
    └── test_canvas_and_ui.py           # Canvas data URL processing & Streamlit AppTest smoke test
```

---

## EMNIST Conventions & Preprocessing Consistency

1. **Orientation**: Raw `torchvision.datasets.EMNIST(split="letters")` images are stored column-major (transposed). `fix_emnist_orientation` applies a spatial transpose (`img.T`) so letters are upright.
2. **Label Mapping**: EMNIST Letters targets are 1-indexed (`1..26` with class `0` reserved as `'N/A'`). `raw_target_to_index` maps `1..26` → `0..25` → `'A'..'Z'`.
3. **Zero-Leakage Splits**:
   - `train`: 90% stratified split of EMNIST `train=True` (`112,320` images; `4,320`/class)
   - `val`: 10% stratified split of EMNIST `train=True` (`12,480` images; `480`/class)
   - `test`: untouched EMNIST `train=False` (`20,800` images; `800`/class)
   - Train-only pixel normalization (`mean = 0.17224`, `std = 0.33096`) computed strictly on `train`.
4. **Inference Preprocessing (`src/alphavision/preprocessing/pipeline.py`)**:
   - Accepts `.png`, `.jpg`, `.jpeg` (RGB, grayscale, RGBA with transparency compositing).
   - Automatically detects dark-on-light vs. light-on-dark polarity and suppresses uneven background lighting.
   - Segments strokes via Otsu thresholding, strips speckle noise, rejects blank or multi-character clutter inputs, adapts ultra-thin high-resolution strokes before downsampling, preserves aspect ratio inside a `24×24` inner box, and centers by center-of-mass on a `28×28` frame.

---

## Confidence Calibration & Uncertainty Rejection

Raw neural-network softmax probabilities are **not** guarantees of correctness. AlphaVision applies post-hoc **Temperature Scaling** (`T = 1.1606` fitted on the 12,480 validation images) and determines all rejection thresholds from validation experiments rather than arbitrary constants:

| Parameter | Value | Validation Rule |
| :--- | :--- | :--- |
| Temperature `T` | `1.1606` | Minimized validation NLL (`0.1340 -> 0.1317`) |
| `confidence_min` | `0.70` | Lowest threshold achieving ≥97.5% selective validation accuracy at high coverage |
| `margin_min` | `0.25` | Top-2 gap catching ambiguous pairs (e.g., `I` vs `L`) within ≤3% correct-ID rejection |
| `entropy_max` | `0.35` | Normalized entropy upper bound tuned on validation ID error catch rate |
| `proto_cosine_min` | `0.7197` | Feature cosine similarity to nearest training class centroid (OOD AUROC `0.9845`) |
| `logit_energy_min` | `6.4566` | LogSumExp logit energy lower bound (OOD AUROC `0.9550`) |

---

## Measured Performance

### 1. Independent EMNIST Letters Test Set (`20,800` untouched images)

| Metric | Measured Result |
| :--- | :--- |
| **Top-1 Accuracy** | **95.36%** |
| **Top-3 Accuracy** | **99.67%** |
| **Macro F1-Score** | **0.9534** |
| **Selective Accuracy (Accepted)** | **98.09%** at **89.23%** coverage |
| **Test ECE (Before → After Temp Scaling)** | `0.0064 -> 0.0022` |
| **Test NLL (Before → After Temp Scaling)** | `0.1341 -> 0.1319` |

*(Per-class analysis shows strong accuracy across most letters, with expected ambiguity between visually identical EMNIST lowercase `l` / uppercase `I` pairs — `I` F1: `0.7193`, `L` F1: `0.7675`, vs. `Z` F1: `0.9956`.)*

### 2. Out-of-Dataset Generalization Stress Suite (`52` samples per scenario)

| Scenario | Raw Top-1 Acc | Accepted Coverage | Selective Accuracy |
| :--- | :--- | :--- | :--- |
| `thin_strokes` | 98.1% | 94.2% | 98.0% |
| `thick_strokes` | 96.2% | 82.7% | 100.0% |
| `small_offcenter` | 96.2% | 90.4% | 100.0% |
| `tilted_handwriting` | 98.1% | 92.3% | 97.9% |
| `light_on_dark` | 98.1% | 92.3% | 97.9% |
| `noisy_shadow_paper` | 98.1% | 94.2% | 98.0% |
| `rgba_transparent_png` | 98.1% | 92.3% | 97.9% |

### 3. Independent OOD & Blank Rejection Rates (`60` samples per category)

| Category | Rejected / Total | Rejection Rate |
| :--- | :--- | :--- |
| `blank` | 60 / 60 | 100.0% |
| `noise` | 60 / 60 | 100.0% |
| `multi_char` | 60 / 60 | 100.0% |
| `scribble` | 58 / 60 | 96.7% |
| `scatter` | 58 / 60 | 96.7% |
| `geometric` | 45 / 60 | 75.0% |

---

## Setup & Installation

Create and activate a Python 3.12 virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install --no-build-isolation --no-deps -e .
```

*(Note: `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cpu` for lightweight CPU PyTorch wheels.)*

---

## Reproducing Training, Calibration & Evaluation

```powershell
# 1. Train AlphaVisionCNN on EMNIST Letters (saves artifacts/alphavision_cnn.pt)
.\.venv\Scripts\python.exe -m alphavision.training.train --epochs 12 --batch-size 512

# 2. Fit validation temperature scaling & rejection thresholds (saves artifacts/calibration.json)
.\.venv\Scripts\python.exe -m alphavision.training.calibrate

# 3. Evaluate on untouched EMNIST test set + generalization stress tests (saves artifacts/evaluation_report.json)
.\.venv\Scripts\python.exe -m alphavision.evaluation.evaluate
```

---

## Launching the Application

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Running Automated Tests

```powershell
.\.venv\Scripts\pytest.exe
```


---

## AlphaVision 2.0 — Full Handwritten Word, Phrase & Arbitrary Sequence Recognition

AlphaVision 2.0 extends the original application with an independent **CRNN + CTC** recognition mode while preserving the AlphaVision 1.0 CNN (`artifacts/alphavision_cnn.pt`), calibration, and single-letter pipeline unchanged.

### Key Capabilities
- **Vocabulary (54 tokens)**: `<blank>` (0), `A-Z` (1–26), `a-z` (27–52), and `<space>` (53) for multi-word phrases and arbitrary mixed-case strings (`QXMPZ`, `aBcDe`, `lloo`, `rnvv`, `xQzPm`).
- **Strictly Lexicon-Free Decoding**: Supports lexicon-free **CTC Prefix Beam Search** and **Greedy CTC Argmax** with zero dictionary lookup, spell-checking, or language-model substitution.
- **CRNN Architecture (`AlphaVisionCRNN`)**: Residual CNN feature extractor collapsing height `48 -> 1` with horizontal stride `4` (`T = W // 4`, `64 <= W <= 512`), followed by a `pack_padded_sequence` 2-layer BiLSTM (`hidden_size=128`, `1,486,870` parameters) and linear CTC head.
- **Sequence Preprocessing (`preprocess_sequence_image`)**: Supports PNG/JPG/JPEG and wide `840x240` canvas drawings, auto polarity detection, i/j dot preservation in the primary text band, aspect-preserving `H=48` scaling, thin-stroke protection, blank detection, multiline rejection, and excessive-clutter rejection.
- **Validation Calibration & Uncertainty Rejection**: Temperature scaling (`T = 1.070`), empirical monotone Platt scaling at both character and sequence levels (verified via optimal Levenshtein alignment), and validation-selected multi-signal gates (`min_sequence_confidence`, `min_char_confidence`, `max_active_entropy`, `max_logit_energy`).

### Dataset Licensing & `--permissive-only` Mode
- **Permissive Datasets (`--permissive-only`)**:
  - **GNHK** (`CC BY 4.0`): `29,819` train / `4,283` val / `10,577` test cropped handwritten words and adjacent multi-word phrases.
  - **EMNIST ByClass**: Case-structured synthetic sequence composer (`train`/`val` disjoint split from raw training set; `test` split strictly held out).
  - **Synthetic Handwriting Fonts**: `7` training fonts with `2` fonts (`PRISTINA.TTF`, `mvboli.ttf`) strictly held out for unseen-font evaluation.
- **Research-Only IAM Data (Enabled by Default, Exclude with `--permissive-only`)**:
  - **IAM Words** (`priyank-m/IAM_words_text_recognition`): `30,000` train / `4,000` val / `6,000` test word crops.
  - **RWTH IAM Lines** (`Teklia/IAM-line` test split, `80` pure-alpha lines `<= 32` characters) used only in evaluation.
  - Note: IAM datasets are restricted to **non-commercial research**. Pass `--permissive-only` to `train_crnn` to exclude IAM completely.

### AlphaVision 2.0 CLI Commands

Train CRNN (default IAM + Permissive research build):
```bash
.\.venv\Scripts\python.exe -m alphavision.training.train_crnn --epochs 14 --batch-size 32 --samples-per-epoch 11200 --val-samples 900 --max-lr 2.4e-3 --num-threads 4
```

Train CRNN strictly on permissive data (excludes IAM):
```bash
.\.venv\Scripts\python.exe -m alphavision.training.train_crnn --permissive-only --epochs 14 --batch-size 32 --samples-per-epoch 11200 --val-samples 900 --max-lr 2.4e-3 --num-threads 4
```

Calibrate temperature, character/sequence confidence, and OOD thresholds on validation splits:
```bash
.\.venv\Scripts\python.exe -m alphavision.training.calibrate_crnn --val-samples 900 --decode-mode beam_search
```

Run independent evaluation, lexicon-bias audit, and stress suite:
```bash
.\.venv\Scripts\python.exe -m alphavision.evaluation.evaluate_crnn --no-download-iam-lines --max-test-per-split 800
```

Launch Streamlit (supports switching seamlessly between AlphaVision 2.0 CRNN and AlphaVision 1.0 CNN):
```bash
.\.venv\Scripts\streamlit.exe run app.py
```

### Measured AlphaVision 2.0 Results (Lexicon-Free Prefix Beam Search)

Training completed in `120.0 min` (`14` epochs, `selection_CER=18.85%` at epoch 14, channel norm `mean=0.1595, std=0.3120`). Validation calibration reduced character-level ECE from `0.0197` to `0.0095` and sequence-level ECE from `0.3382` to `0.0458` (`T=1.070`), achieving `90.16%` clean-ID retention and `96.67%` validation OOD rejection at the selected 5th-percentile thresholds.

| Test Benchmark | Samples | CER | Exact Seq Acc | CI-CER | Char ECE | Accepted Coverage | Selective Seq Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iam_test_words` | 800 | 18.64% | 57.00% | 17.96% | 0.0080 | 68.9% | 72.05% |
| `iam_rwth_writer_disjoint_lines` | 80 | 23.57% | 3.75% | 23.27% | 0.0507 | 13.8% | 9.09% |
| `gnhk_test_words` (Beam) | 800 | 40.96% | 29.88% | 39.20% | 0.0306 | 40.0% | 57.50% |
| `gnhk_test_phrases` | 800 | 44.00% | 10.38% | 42.39% | 0.0335 | 26.6% | 30.05% |
| `arbitrary_random_emnist_test` | 500 | 12.61% | 50.00% | 7.39% | 0.0143 | 83.8% | 55.13% |
| `arbitrary_random_unseen_fonts_test` | 400 | 15.77% | 55.25% | 14.71% | 0.0239 | 72.8% | 73.20% |

- **Lexicon-Bias Audit (`n=120` paired samples)**: English words achieved `9.31%` CER (`63.33%` exact seq accuracy) vs. length-matched random letter permutations at `13.03%` CER (`52.50%` exact seq accuracy) — a `+3.72` percentage-point CER difference without any dictionary decoding.
- **Arbitrary & Confusable Probes**: Exact matches on `aBcDe` (`95.8%`), `lloo` (`64.6%`), `rnvv` (`69.3%`), `xQzPm` (`87.5%`), and `hello world` (`94.0%`); 1-character misses on `QXMPZ` (`QXMFZ`) and `Alpha Vision` (`Hlpha Vision`).
- **Rejection & Stress Summary**: Polarity invariance (`dark_on_light` `11.84%` vs `light_on_dark` `11.40%` CER); `slanted_rotated` stress increases CER to `21.93%`; blank (`3/3`), invalid input (`InvalidImageError`), and multiline (`True`) guards passed; independent test OOD rejection reached `43/45` (`95.56%`).
- **Measured Limitations**: Unconstrained camera-photo GNHK notes (`40.96%` word CER) and long multi-word RWTH lines scaled down to `W<=512` (`96.25%` full-line SER even when CER is `23.57%`) remain challenging without word-level segmentation or line unwarping. Single-line inputs only; multi-line paragraphs are intentionally rejected by the preprocessing layout guard.

---

## AlphaVision 2.1 — Improved (Experimental Sequence Candidate & Side-by-Side Comparison)

The Streamlit Word / Sequence mode exposes a version selector allowing users to compare **AlphaVision 2.0 — Original** (initial default) and **AlphaVision 2.1 — Improved** (newer experimental candidate) on the exact same drawing canvas or uploaded image without modifying AlphaVision 1.0 or overwriting existing `2.0` artifacts:

- **AlphaVision 2.0 — Original**: `artifacts/alphavision_crnn.pt` + `artifacts/crnn_calibration.json` (`512 px` max strip width, standard Otsu thresholding, `T=1.070`).
- **AlphaVision 2.1 — Improved**: `artifacts/alphavision_crnn_v21.pt` + `artifacts/crnn_calibration_v21.json` (`1.25x` horizontal expansion to `640 px` max strip width, dual-threshold hysteresis stroke preservation, border rule suppression, thin-stroke protection, stroke-safe augmentation, `T=1.057`).

### Reproducing AlphaVision 2.1 Training, Calibration & Comparison

```powershell
# 1. Train separate v2.1 candidate CRNN (14 epochs, profile='v21')
.\.venv\Scripts\python.exe -m alphavision.training.train_crnn --profile v21 --epochs 14 --batch-size 32 --samples-per-epoch 11200 --val-samples 900 --max-lr 2.4e-3 --num-threads 4

# 2. Fit validation calibration & rejection gates (saves artifacts/crnn_calibration_v21.json)
.\.venv\Scripts\python.exe -m alphavision.training.calibrate_crnn --profile v21 --val-samples 900 --decode-mode beam_search

# 3. Evaluate v2.1 standalone and run locked 1:1 comparison vs v2.0
.\.venv\Scripts\python.exe -m alphavision.evaluation.evaluate_crnn --profile v21 --no-download-iam-lines --max-test-per-split 800
.\.venv\Scripts\python.exe -m alphavision.evaluation.compare_crnn --max-real-per-split 1200 --num-threads 4
```

### Measured Comparison (`crnn_v21_vs_v20_comparison.json`, Lexicon-Free Prefix Beam Search)

Neither model is universally superior across every metric; each model carries distinct measured trade-offs:

| Benchmark | Paired `n` | v2.0 CER | v2.1 CER | v2.0 Seq Acc | v2.1 Seq Acc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Aggregate Real Splits** | 3,680 | 38.84% | **38.40%** | 29.89% | **30.33%** |
| `iam_test_words` | 1,200 | 19.11% | **18.82%** | **55.42%** | 55.00% |
| `gnhk_test_words` | 1,200 | 43.19% | **42.36%** | 26.50% | **27.75%** |
| `gnhk_test_phrases` | 1,200 | 48.54% | 48.54% | 9.50% | **10.00%** |
| `iam_rwth_writer_disjoint_lines` | 80 | 23.57% | **21.50%** | 3.75% | 3.75% |
| **Aggregate Synthetic (Raw)** | 660 | **13.11%** | 13.81% | 51.21% | **51.97%** |
| `required_probes` (`QXMPZ`, `aBcDe`, `lloo`, `rnvv`, `xQzPm`, `HELLO`, `Alpha Vision`) | 42 | **7.50%** | 8.75% | **69.05%** | 64.29% |

- **Targeted confusions**: On paired real data, `O -> D` dropped `4 -> 2` and `r -> h` dropped `9 -> 4`, while `O -> o` case flips increased (`13 -> 19` real; `3 -> 9` synthetic); on unseen synthetic fonts, `r` accuracy rose `79.41% -> 91.18%` and `t` accuracy rose `80.00% -> 86.67%`.
- **OOD rejection & latency**: Independent OOD rejection improved from `95.56%` (`43/45`) to `97.78%` (`44/45`). Mean single-sample CPU inference latency across 80 raw RGB images was `83.33 ms` (`v2.0`) vs. `101.03 ms` (`v2.1`).

---

## AlphaVision 2.2 — Multi-Scale Line & Experimental Page Segmentation

AlphaVision `2.2` adds an optional `MultiScaleLineCRNN` (`H=64`, `<=1280 px`, `74` printable characters + `<blank>`, strictly lexicon-free) with separate **Handwritten Line Recognition** and **Multi-Line / Page Recognition (Experimental)** modes. AlphaVision `1.0`, `2.0` (default), and `2.1` remain completely preserved.

### Switching Page Segmentation Algorithms (`Production` vs `Experimental Approach B`)

Under **AlphaVision 2.2 — Experimental** -> **Multi-Line / Page Recognition (Experimental)**:

1. **Streamlit UI selector (`alphavision_v22_page_segmenter`):**
   - **Production Segmenter (Default RLSA + DP)** *(default)* — uses the preserved `src/alphavision/preprocessing/line_segmentation.py`.
   - **Experimental Approach B (Vertical-Stroke Strip Tracking)** — uses `src/alphavision/preprocessing/line_segmentation_b.py` (multi-angle/dotted-rule & spiral-coil cleanup, vertical-stroke projection across 7 overlapping strips, Hungarian baseline tracking, column-gutter corridor protection, tracked-midline DP seam splitting, and explicit `max_lines` truncation reporting).
   - Switching the control on an already-uploaded page image clears stale predictions and re-runs recognition on the identical image without re-uploading.

2. **Python API (`predict_page_image` & standalone segmenters):**
   ```python
   from alphavision.inference.v22_predictor import AlphaVisionV22Predictor
   from alphavision.preprocessing.line_segmentation_b import segment_page_into_lines_b

   predictor = AlphaVisionV22Predictor.from_artifacts()

   # Preserved Production default (segmentation_method="production")
   prod_res = predictor.predict_page_image("page.jpg")

   # Experimental Approach B segmenter
   exp_res = predictor.predict_page_image("page.jpg", segmentation_method="approach_b")
   # Check explicit truncation safeguard: exp_res.segmentation_truncated, exp_res.segmentation_warning

   # Standalone segmentation-only call
   seg = segment_page_into_lines_b("page.jpg", max_lines=40)
   ```

---

## Public Repository Checkpoint Availability & Licensing Notice

See [docs/DATASET_PROVENANCE.md](docs/DATASET_PROVENANCE.md) for dataset provenance, citations, and licensing constraints.

- **Included in this public GitHub repository:**
  - `artifacts/alphavision_cnn.pt` (**AlphaVision 1.0**, trained strictly on EMNIST Letters / NIST SD 19 — Public Domain).
  - All validation calibration JSONs (`calibration.json`, `crnn_calibration*.json`), training histories, evaluation reports, and plots.
- **Withheld from public GitHub redistribution (IAM-derived training provenance):**
  - `artifacts/alphavision_crnn.pt` (**AlphaVision 2.0**), `artifacts/alphavision_crnn_v21.pt` (**AlphaVision 2.1**), and `artifacts/alphavision_crnn_v22.pt` (**AlphaVision 2.2**) were trained with splits from the **IAM Handwriting Database** (FKI / University of Bern), which is restricted to non-commercial research with registration and does not grant public weight redistribution permission.
  - Users can either:
    1. **Train fresh redistributable weights locally** using `--permissive-only` (GNHK CC BY 4.0 + EMNIST + Synthetic fonts only — see CLI commands above), or
    2. **Supply licensed/private checkpoints at runtime** via `docker_entrypoint.py` (`ALPHAVISION_PRIVATE_MODELS_DIR`, `HF_MODEL_REPO` + `HF_TOKEN`, or `ALPHAVISION_PRIVATE_MODELS_BASE_URL` + `ALPHAVISION_PRIVATE_MODELS_BEARER_TOKEN`).

## Docker / Hugging Face Spaces Hosting Configuration

This repository includes `Dockerfile`, `.dockerignore`, `.streamlit/config.toml`, and `docker_entrypoint.py` (port `7860`, `python:3.12-slim`, non-root user, SHA-256 verification on private checkpoint provisioning).
