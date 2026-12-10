# MTA-TransUNet

**Multi-Task Auxiliary Transformer U-Net** for cervical cytology region localisation and Normal–Abnormal recognition.

This repository contains the manuscript implementation and the archived experimental outputs for the internal CRIC Cervix evaluation and the reported Mendeley liquid-based cytology (LBC) zero-shot evaluation. The model uses a MiT-B2 encoder, a U-Net decoder and an auxiliary image-level prediction head; the final configuration does not use scSE attention.

## 1. Repository contents

| Path | Description |
| --- | --- |
| `MTA_TransUNet_manuscript.ipynb` | Main implementation in notebook form, including training, evaluation, ablations, robustness, independent-seed analysis and manuscript figure generation. |
| `MTA_TransUNet_final.py` | Plain Python version of the same notebook cells, intended for Linux/Colab. |
| `verify_repository.py` | Standalone audit of the archived CSVs; no dataset, checkpoints, GPU or inference required. |
| `requirements.txt` | Unpinned dependencies for the complete implementation. |
| `tables/` | Eight original evaluation CSVs. |
| `logs/` | Ten main-run and six additional independent-seed training histories. |
| `training_history_summary.csv` | Supplied summary of all 16 histories. |
| `export_manifest.csv` | Original SHA-256 hashes, row counts and column counts for the 24 experimental CSVs. |
| `verification/` | Derived audit results recalculated from the archived CSVs, separate from original evidence. |
| `exploratory/` | Historical analyses outside the manuscript reproduction pipeline. |

The archive includes the actual experimental CSV files, not simulated results. All 24 files match the supplied export manifest byte-for-byte. No raw microscopy images, annotations, model checkpoint binaries, original repository-root configuration files or generated figure files are distributed in this package.

## 2. Verify the results without retraining

From the repository root, in a Python environment with the required audit dependencies:

```bash
python -m pip install numpy pandas scipy scikit-learn statsmodels
python verify_repository.py
```

To save recalculated summaries to a separate directory:

```bash
python verify_repository.py --derived verification_rerun
```

The audit checks the original manifest, SHA-256 hashes, CSV dimensions, expected model and seed groups, matching image identifiers, training-history maxima and the validation checkpoint improvement rule. It also recalculates internal mDice and cell AUC, external balanced accuracy, sensitivity and AUC, and the final paired Wilcoxon/Holm and Friedman/Nemenyi statistics. `verification/` contains the output of a successful local audit. The audit does not independently verify dataset provenance, trained model weights, raw image predictions, timing, or the chronological order of architecture-selection decisions.

## 3. Archived experimental evidence

| File in `tables/` | Rows | Description |
| --- | ---: | --- |
| `per_image_test_metrics.csv` | 1,040 | 104 test images for ten model configurations, including three ablations. |
| `per_image_screening_scores.csv` | 1,040 | Internal image labels and abnormal-region screening scores. |
| `per_cell_predictions.csv` | 27,590 | 2,759 annotated cells for ten configurations. |
| `multiseed_per_image.csv` | 936 | 104 images for three models and three seeds. |
| `multiseed_per_cell.csv` | 24,831 | 2,759 cells for three models and three seeds. |
| `multiseed_per_seed.csv` | 9 | Per-seed summary for the same three models. |
| `mendeley_zeroshot_cells.csv` | 14,235 | 4,745 annotated cells for three external evaluation models. |
| `mendeley_zeroshot_images.csv` | 2,877 | 959 external images for three models. |
| **Total** | **72,558** | Evaluation records, including repeated predictions and summary rows, not unique samples. |

The main runs use seed 42. Additional seeds 7 and 2024 are available for MTA-TransUNet, SegFormer (MiT-B2) and U-Net++ (R34). The internal dataset contains 399 images, with 104 test images. The Mendeley LBC external evaluation contains 959 images and 4,745 cells; this is the annotated box export, not the original image-level release.

### Selected checks from the archived results

| Metric | Recalculated value (rounded) |
| --- | ---: |
| MTA-TransUNet internal mean mDice ± sample SD (%) | 69.85 ± 15.48 |
| SegFormer internal mean mDice ± sample SD (%) | 68.17 ± 15.26 |
| MTA-TransUNet internal cell AUC | 0.974 |
| MTA-TransUNet external cell AUC | 0.934 |
| MTA-TransUNet external cell balanced accuracy (%) | 80.33 |
| MTA-TransUNet external cell sensitivity (%) | 64.57 |
| Friedman chi-squared (seven main models) | 80.07 |
| Friedman p-value | 3.5e-15 |
| Nemenyi critical difference (alpha = 0.05) | 0.88 |

The internal region-localisation metric is calculated against box-derived reference masks, not manually delineated cell contours. The external results should not be interpreted as autonomous screening performance.

## 4. Full implementation and execution

Use the notebook in Colab, or the matching Python script in a compatible Linux environment. Install dependencies with `python -m pip install -r requirements.txt`. The original environment versions were not supplied as a lockfile; exact numerical reproduction is not guaranteed with arbitrary newer package versions.

Set the dataset locations before executing any cells. In Colab:

```python
from google.colab import drive
drive.mount('/content/gdrive')
import os
os.environ['CERVIX_ROOT'] = '/content/gdrive/MyDrive/cervical'
os.environ['CERVIX_MEN_DRIVE'] = '/content/gdrive/MyDrive/Mendeley-dataset'
```

Replace these example paths with the actual dataset directories. `CERVIX_ROOT` must contain `train`, `valid` and `test` splits with the corresponding annotations. `CERVIX_MEN_DRIVE` must identify the annotated Mendeley LBC export. A fresh runtime is recommended to avoid reusing an unrelated external-data cache. The external evaluation now checks that the post-overlap cohort contains 959 images and 4,745 cells; if these counts differ, execution stops instead of silently evaluating another release.

To run the Python version after configuring the paths (the Drive should already be mounted in Colab):

```bash
python MTA_TransUNet_final.py
```

Full execution writes under `$CERVIX_ROOT/results_q1_proposed/`. Use a separate working data directory to preserve the archived outputs in this package. To reuse trained models, place the original checkpoint `.pt` files, corresponding `.done` markers and histories in the original `results_q1_proposed/checkpoints/` and `results_q1_proposed/logs/` locations. The existing resume code skips completed training when these files exist; if they are absent, it may train models. For auditing only, run `verify_repository.py` instead. Use a trusted source for model checkpoint binaries.

The training limit is 40 epochs, early-stopping patience is 10, and the principal training seed is 42. The final training and evaluation algorithms are preserved. The main notebook exports the per-image scores, multi-seed cell predictions and external image predictions in addition to the previously saved CSVs. Figure and table filenames follow the original implementation and may differ from revised manuscript numbering. The notebook and script have passed static syntax checks; full training and inference have not been rerun in the packaging environment. Runtime-dependent values, particularly latency, require the original hardware and environment for comparison.

## 5. Class-weight calculation

Class weights are calculated from the inverse square root of training-set pixel frequencies, with a numerical stability constant of `1e-8`. They are normalised to a mean of one and capped at 10:

```python
CE_W = 1 / np.sqrt(PIX_FREQ + 1e-8)
CE_W = np.minimum(CE_W / CE_W.mean(), 10.0)
```

For three nonnegative class weights normalised to a mean of one, each weight is at most 3. The cap of 10 is therefore inactive for this configuration and does not affect the weights. The original implementation is retained.

## 6. Architecture and checkpoint selection

Validation mDice is the mean Dice of the two foreground classes, calculated from the pooled validation confusion matrix. Background is excluded. The checkpoint is updated when validation mDice increases by more than `1e-4` on the fractional scale. The code identifies validation mDice as the criterion for final configuration selection; the archived histories support this choice.

| Configuration | Checkpoint filename | Best validation mDice (%) | Epoch |
| --- | --- | ---: | ---: |
| Final MTA-TransUNet | `w_o_scSE_attention.pt` | 68.5783 | 21 |
| + scSE attention | `MTA_TransUNet.pt` | 67.9298 | 24 |
| − auxiliary head | `minus_auxiliary_head.pt` | 67.5912 | 15 |
| − transformer encoder | `minus_transformer_encoder.pt` | 66.4077 | 32 |

The earlier `w_o_auxiliary_head` and `w_o_transformer_encoder` histories are not used by the final evaluation mapping and are excluded from the 16 final histories. The source code and supplied histories establish the mapping and the selection rule. Actual checkpoint binary metadata can be audited when the binaries are available; this package does not contain them.

## 7. Exploratory analyses and repository cleanup

The `exploratory/` directory contains historical source notebooks for redundant CRIC evaluation, original Mendeley release analysis, release reconciliation and few-shot adaptation. These are retained for provenance only, not run by the main implementation, and not part of the reported manuscript evaluation. The redundant CRIC analysis is not an independent external validation. A separate SIPaKMeD implementation was not present in the provided notebook.

The ten obsolete root configuration files (old 60-epoch settings, Attention U-Net, personal paths, old labels and SIPaKMeD) are not included in this new package. The existing live repository was not supplied or modified, so those files must still be reviewed and archived or removed there if present. No original research files have been deleted. Before publishing, review the source archives for any remaining local paths and confirm applicable dataset redistribution permissions.
