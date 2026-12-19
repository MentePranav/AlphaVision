# AlphaVision

**AlphaVision** is a multi-version handwritten English recognition application built with PyTorch, OpenCV, Pillow, NumPy, Matplotlib, and Streamlit.

## Recognition Systems

1. **AlphaVision 1.0 — Single Letter A–Z (`AlphaVisionCNN`)**
   - Individual uppercase/lowercase handwritten letter classification (A–Z) with calibrated confidence, 26-class probability breakdown, blank detection, and prototype/energy out-of-distribution rejection.
2. **AlphaVision 2.0 — Original (`AlphaVisionCRNN`)** *(Default in Sequence Mode)*
   - Lexicon-free CRNN word, phrase, and arbitrary sequence recognition (`A–Z`, `a–z`, space) without dictionary or language-model substitution.
3. **AlphaVision 2.1 — Improved (`AlphaVisionCRNN`)**
   - Selectable version featuring `1.25x` horizontal expansion (up to `640 px`), dual-threshold hysteresis, and localized hairline stroke retention for side-by-side comparison with v2.0.
4. **AlphaVision 2.2 — Experimental (`MultiScaleLineCRNN`)**
   - Multi-scale `H=64` CRNN with conditional positional encoding and residual self-attention supporting 74 characters + CTC blank (mixed case, digits, spaces, and punctuation `.,'"?!-:;()`).
   - **Handwritten Line Recognition:** Interactive canvas and line-image upload with calibrated confidence and per-character uncertainty spans.
   - **Multi-Line / Page Recognition (Experimental):** Bounding-box page-to-line transcription preserving line breaks with selectable **Production Segmenter (Default RLSA + DP)** and **Experimental Approach B (Vertical-Stroke Strip Tracking)**.

## Model Weights & Licensing Notice

See [docs/DATASET_PROVENANCE.md](docs/DATASET_PROVENANCE.md) for dataset provenance and licensing.

- **Included in this public repository:** `artifacts/alphavision_cnn.pt` (AlphaVision 1.0, trained on EMNIST Letters / NIST SD 19) plus calibration and evaluation metadata JSON/PNG artifacts.
- **Excluded from public Git redistribution:** `artifacts/alphavision_crnn.pt` (v2.0), `artifacts/alphavision_crnn_v21.pt` (v2.1), and `artifacts/alphavision_crnn_v22.pt` (v2.2). These three checkpoints were trained with the **IAM Handwriting Database** (non-commercial research license; public redistribution of derived weights is withheld). For live hosting, supply them via private artifact storage as configured below.

## Deployment Setup (Hugging Face Spaces — Docker SDK)

This repository includes a `Dockerfile` (`python:3.12-slim`, port `7860`, non-root user) and `docker_entrypoint.py`.

To enable AlphaVision `2.0`, `2.1`, and `2.2` on a private/restricted Hugging Face Space without putting IAM-derived weights in public Git:

1. Create a **private** Hugging Face Model repository (for example, `<your-username>/alphavision-private-weights`) and upload the unmodified checkpoints:
   - `alphavision_crnn.pt`
   - `alphavision_crnn_v21.pt`
   - `alphavision_crnn_v22.pt`
2. Create a Hugging Face Space using the **Docker** SDK (`app_port: 7860`) pointing to this repository.
3. In Space **Settings → Variables & Secrets**, add:
   - **Variable** `HF_MODEL_REPO` = `<your-username>/alphavision-private-weights`
   - **Secret** `HF_TOKEN` = read-only Hugging Face access token
   *(Alternatively, mount a private volume at `/data/models` and set `ALPHAVISION_PRIVATE_MODELS_DIR=/data/models`, or configure `ALPHAVISION_PRIVATE_MODELS_BASE_URL` + `ALPHAVISION_PRIVATE_MODELS_BEARER_TOKEN`.)*

`docker_entrypoint.py` verifies exact SHA-256 checksums before launching Streamlit. If private credentials are not configured, AlphaVision 1.0 continues operating normally while v2.0/v2.1/v2.2 report explicit missing-checkpoint errors without fallback.

## Running Locally

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .
# Optional (if you own the local IAM-trained checkpoints): place .pt files in artifacts/ or set ALPHAVISION_PRIVATE_MODELS_DIR
streamlit run app.py
```
