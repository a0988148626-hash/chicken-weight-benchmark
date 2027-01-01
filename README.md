# chicken-weight-benchmark

Code, logs and prediction files for the study *Leakage-aware benchmarking of single-image body-weight regression for chickens on public data: effects of backbone, input processing and evaluation protocol* (Ryan Pan; manuscript in preparation).

All results are **exploratory benchmarks** (three random seeds, weight-grouped splits, cluster bootstrap intervals). They should not be read as the performance of any product.

## Contribution
This work does not propose a new network. Its contribution is a **leakage-aware evaluation protocol** for single-image body-weight regression on public chicken data, and a re-assessment of common modelling choices under that protocol:

1. **Leakage audit** (`code/analysis/audit_leak.py`): detects mirrored and near-duplicate images in the public dataset and quantifies how much of the apparent accuracy of random splits depends on them, by comparing random, copy-grouped and weight-grouped cross-validation.
2. **Weight-grouped test splits** (seeds 0, 1, 2; 20% of distinct weight values held out), so that images with the same weight value never appear in both training and test sets.
3. **Cluster-bootstrap intervals** (`code/analysis/stats_boot.py`, 5,000 resamples over groups) for every pairwise comparison, so that differences between methods are reported with uncertainty rather than as single-seed point estimates.
4. **Systematic comparison under this protocol**: six frozen backbones, ResNet18 / ConvNeXt-T / DINOv2 fine-tuning, detection-crop and segmentation input processing, and augmentation strength.

Headline results (test sets, weight-grouped splits; see `results/`):
- Under the grouped protocol, fine-tuned ConvNeXt-T reaches a pooled MAPE of 14.4% (MAE 59.7 g) versus 21.1% (MAE 89.1 g) for ResNet18, and versus 20.3% for frozen ConvNeXt-T (`results/ft_convnext_results.json`).
- Fine-tuned DINOv2 is comparable to ConvNeXt-T (per-seed MAPE 18.1 / 14.5 / 14.6 vs 16.2 / 13.3 / 13.8; `results/ft_dino_results.json`).
- Among frozen backbones with a ridge head, DINOv2 ViT-S/14 has the lowest mean MAPE (per-seed 21.4 / 19.2 / 18.1; `results/backbones_results.json`).
- Fine-tuning improves on the ridge baseline with a cluster-bootstrap 95% interval for the MAPE difference of [-5.1, -2.0] percentage points on the scale-excluded subset, whereas differences among the input-processing variants (full image, box, mask) have intervals that include zero (`results/stats_boot_results.json`).
- Leakage audit (`results/leak_audit.txt`; frozen ResNet50 features + ridge head, 5-fold CV, 5 seeds): 33.9% of images have a mirrored copy in the dataset (33.8% a mirrored copy with the same weight) and 35.9% belong to a cluster of near-duplicates. With random splits, 29.0% of test images have a near-duplicate in the training set, versus 0.0% for copy-grouped and 0.3% for weight-grouped splits. The corresponding errors are:

  | Split | MAE (g) | MAPE (%) | R² | Test images with a near-duplicate in training |
  |---|---|---|---|---|
  | Random | 99.7 ± 0.4 | 21.3 ± 0.1 | 0.816 | 29.0% |
  | Copy-grouped | 103.1 ± 0.6 | 22.1 ± 0.1 | 0.804 | 0.0% |
  | Weight-grouped | 113.1 ± 1.5 | 24.2 ± 0.2 | 0.760 | 0.3% |

  With this frozen-feature baseline the inflation from duplicates alone is modest (about 0.8 MAPE points from random to copy-grouped); most of the gap to random splits (about 2.9 MAPE points) appears once whole weight values are held out.

These are exploratory benchmarks on public data with three seeds; they show that conclusions depend on the split protocol, not that any model is deployment-ready.

## What is in this repository
| Folder | Content |
|---|---|
| `code/weight/` | Data download, CLIP scale filter, YOLO detection/cropping, segmentation, ridge baselines and ResNet18 fine-tuning scripts for the chicken weight images |
| `code/analysis/` | Frozen-backbone comparison, fine-tuning of ConvNeXt-T / DINOv2, augmentation comparison, cluster bootstrap (`stats_boot.py`), leakage decomposition, broiler feature-table check, audit scripts |
| `code/turkey/` | Fine-tuning script for the individually identified turkey dataset |
| `code/gas_drift/` | Sensor-array drift experiment (supplementary task) |
| `predictions/`, `turkey/` | Test-set predictions (`y_true`, `y_pred`, `idx`) and logs per seed |
| `logs/`, `results/` | Training logs (the `FINAL` line is the reported result) and JSON result files |
| `figures_en/` | English manuscript figures and the script that draws them |

## Data availability
No raw images, datasets or cached feature arrays (`*.npy`) are redistributed here. All datasets are public and must be downloaded from their original sources; check each licence before use.

| Data | Source | Note |
|---|---|---|
| Chicken weight images | Hugging Face `xiannovoa/poultry-weight-dataset` (merged from Mendeley Data `zrs8kk9dvr` and a Roboflow Universe project) | Repository card states MIT, but the content derives from the two sources; check their licences before commercial use. <!-- TODO(author): record the dataset revision/commit and download date used --> |
| Turkey RGB-D | Molins, Palazzetti & Casella (2026), Penn State Data Commons, doi:10.26208/mgqv-9y15 | Use the licence on the original source page |
| Broiler feature table | https://github.com/GoldfishFive/MFF-GBDT (Li et al., 2023, *Animals* 13, 3721) | No licence stated; ask the authors before reuse. <!-- TODO(author): record commit --> |
| Gas sensor drift | UCI Machine Learning Repository, dataset 270 | CC BY 4.0 |

What **is** shared here: training logs, result JSON files, test-set predictions (`y_true`, `y_pred`, `idx`) for every reported run, and the code to regenerate tables and figures from them. <!-- TODO(author): confirm that publishing per-image predictions/indices is permitted by the dataset licences. -->

Not shared: the custom poultry detector weights used for cropping (`yolo_w/`, `yolo_v2/`). <!-- TODO(author): state why (size/licence/training data) and whether the main results can be reproduced without them (e.g. via the no-crop variants). -->

## Reproducing
### Environment
Scripts were run on a 4-core CPU container (Python 3.13, PyTorch 2.16, timm, scikit-learn, Ultralytics 8.4). <!-- TODO(author): add requirements.txt (pip freeze of the run environment) and reference it here: `pip install -r requirements.txt` -->

### Paths
Paths are hard-coded to `/home/user/work/` (data in `data_hf/`, cached features in the same folder); a few scripts also use `/home/user/turkey/`, `/home/user/yolo_w/` and `/home/user/yolo_v2/`. Edit the path constants at the top of each script (search for `/home/user`). <!-- TODO(author): ideally replace by one WORKDIR environment variable. -->

### Order of steps
<!-- TODO(author): verify each step and map it to the table/figure in the manuscript. Draft based on file names and the run_*.sh scripts: -->
1. **Download data**: `python code/weight/dl_hf.py`
2. **Preprocess**: scale filter `code/weight/clip_scale.py`; detection/cropping `yolo_boxes*.py`, `make_crops*.py`; segmentation `make_seg.py`
3. **Frozen-backbone comparison**: `bash code/analysis/run_backbones.sh` (EfficientNet-B0, ConvNeXt-T, DINOv2-S, CLIP ViT-B/32, ResNet18 features; ResNet50 features are produced by `code/weight/weight_feat.py`), then `code/analysis/eval_backbones.py`
4. **Fine-tuning** (seeds 0, 1, 2): `code/weight/ft_weight*.py` (ResNet18 variants); `bash code/analysis/run_ft_bb.sh <model> <tag> <lr>` (ConvNeXt-T); `bash code/analysis/run_ft_dino.sh` (DINOv2); `bash code/analysis/run_ft_aug.sh` (augmentation comparison)
5. **Statistics and audits**: `code/analysis/stats_boot.py` (cluster bootstrap), `audit_leak.py`, `audit2.py`, `audit3.py` (leakage decomposition), `broiler_feat.py`
6. **Turkey and gas-drift tasks**: `code/turkey/`, `code/gas_drift/`
7. **Figures**: `python figures_en/make_figures_en.py`

Seeds 0, 1, 2 define the weight-grouped splits (20% of distinct weight values as test set). Fine-tuning takes about 13, 47 and 60 minutes per seed for ResNet18, ConvNeXt-T and DINOv2 on this hardware.

### Note on `imgs224.npy`
`audit_leak.py` and `stats_boot.py` read `imgs224.npy` (all images resized to 224x224 RGB, `uint8`, shape `(N, 224, 224, 3)`, same row order as `labels.csv`), but no script in this repository creates it. <!-- TODO(author): add the script you used, or state the resize method. The leakage numbers above were reproduced with a plain bilinear `PIL` resize to 224x224, because the audit compares 16x16 grayscale thumbnails and is insensitive to this choice. -->

### Which script version is final?
<!-- TODO(author): several variants exist (ft_weight_crop / cropv2 / seed / seed_pred / 384 / noscale ...). List which one produced each reported number. -->

### Results map
<!-- TODO(author): fill in -->
| Manuscript item | Files |
|---|---|
| Table 1 | `results/...` |
| Figure 2 | `figures_en/fig2_pred_vs_true.png`, `predictions/...` |

## Licence and third-party terms
The code in this repository is released under the MIT licence (see `LICENSE`). Data and third-party models keep their own licences. YOLO11 weights/library are AGPL-3.0.

## Citation
<!-- TODO(author): replace once a preprint/DOI exists (Zenodo can mint one from a GitHub release). Suggested CITATION.cff to add alongside. -->
If you use this code, please cite the manuscript (in preparation):
Pan, R. *Leakage-aware benchmarking of single-image body-weight regression for chickens on public data: effects of backbone, input processing and evaluation protocol.* Manuscript in preparation.

## AI-assistance disclosure
<!-- TODO(author): if generative AI tools were used to write or edit code, README or manuscript, say so here and in the journal's declaration (required by Computers and Electronics in Agriculture at submission). -->
