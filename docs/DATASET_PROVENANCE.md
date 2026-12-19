# AlphaVision Dataset Provenance, Licensing & Split Isolation

All datasets used across AlphaVision `1.0`, `2.0`, `2.1`, and `2.2` follow strict provenance and licensing boundaries:

| Dataset | Source | License | Commercial Use | Splits & Integrity |
| :--- | :--- | :--- | :---: | :--- |
| **EMNIST Letters / ByClass** | NIST Special Database 19 via `torchvision.datasets.EMNIST` | Public Domain / NIST Terms | Permitted | Stratified train/val within `train=True`; official `train=False` split strictly isolated for testing. |
| **GNHK (GoodNotes Handwriting Kollection)** | `GoodNotes/GNHK-dataset` (Lee, Chung, & Lee, ICDAR 2021) / HF `radhakrishnadeshpande/gnhk-pagelevel` | **CC BY 4.0** (attribution required) | Permitted | Split strictly by page image (`515` raw train pages partitioned by page into train/val; `172` test pages strictly held out — verified 0 filename and 0 image SHA-256 overlap). |
| **Synthetic Fonts & Sequences** | Local Windows script/print TTF fonts + unbiased generators | Permissive synthetic rendering | Permitted | Train fonts separated strictly from held-out evaluation fonts (`PRISTINA.TTF`, `mvboli.ttf`). |
| **IAM Handwriting Database — RWTH Line Split** | FKI Bern IAM Database / RWTH Aachen OpenSLR SLR56 split (`Teklia/IAM-line`) | **Non-Commercial Research Only** | **Prohibited** | Writer-disjoint Aachen split (`6,482` train / `976` val / `2,915` test lines). Hugging Face mirror MIT tags apply only to metadata wrappers and do **not** override original IAM non-commercial restrictions. Do not redistribute IAM images, labels, or restricted weights. Excluded completely when `--permissive-only` is set. |
| **IAM Words (`priyank-m/IAM_words_text_recognition`)** | HF mirror of IAM cropped words (`v2.0`/`v2.1` only) | **Non-Commercial Research Only** | **Prohibited** | Mirror strips writer/form filenames (`image.path = None`). Therefore `v2.2` **excludes** `iam_words` to guarantee zero writer leakage into the RWTH Aachen test writers, using only `Teklia/IAM-line` splits. |

## Required Attributions

- **GNHK (CC BY 4.0):**
  > Alex W. C. Lee, Jonathan Chung, and Marco Lee, *"GNHK: A Dataset for English Handwriting in the Wild,"* International Conference on Document Analysis and Recognition (ICDAR), 2021. Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
- **IAM Handwriting Database (Non-Commercial Research):**
  > U.-V. Marti and H. Bunke, *"The IAM-database: an English sentence database for offline handwriting recognition,"* International Journal on Document Analysis and Recognition (IJDAR), 5:39–46, 2002. Aachen splits: OpenSLR SLR56.
