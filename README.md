# chicken-weight-benchmark

Code, logs and aggregate results for the study *Leakage-aware benchmarking of single-image body-weight regression for chickens on public data: effects of backbone, input processing and evaluation protocol* (Ryan Pan; submitted to a journal, preprint on Zenodo: https://doi.org/10.5281/zenodo.25894586).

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
- Leakage audit (`logs/stats_boot.log`, Table 1 of the manuscript; frozen ResNet50 features + ridge head, 5-fold CV repeated 5 times; `results/leak_audit.txt` is an independent re-run that agrees within about 1 g MAE): 33.9% of images have a mirrored copy in the dataset (33.8% a mirrored copy with the same weight) and 35.9% belong to a cluster of near-duplicates. With random splits, 28.9% of test images have a near-duplicate in the training set, versus 0.0% for copy-grouped and 0.4% for weight-grouped splits. The corresponding errors are:

  | Split | MAE (g) | MAPE (%) | R² | Test images with a near-duplicate in training |
  |---|---|---|---|---|
  | Random | 99.7 | 21.3 | 0.818 | 28.9% |
  | Copy-grouped | 103.5 | 22.1 | 0.804 | 0.0% |
  | Weight-grouped | 112.2 | 24.2 | 0.765 | 0.4% |

  With this frozen-feature baseline the inflation from duplicates alone is modest (about 0.8 MAPE points from random to copy-grouped); most of the gap to random splits (about 2.9 MAPE points) appears once whole weight values are held out.

These are exploratory benchmarks on public data with three seeds; they show that conclusions depend on the split protocol, not that any model is deployment-ready.

## What is in this repository
| Folder | Content |
|---|---|
| `code/weight/` | Data download, CLIP scale filter, YOLO detection/cropping, segmentation, ridge baselines and ResNet18 fine-tuning scripts for the chicken weight images |
| `code/analysis/` | Frozen-backbone comparison, fine-tuning of ConvNeXt-T / DINOv2, augmentation comparison, cluster bootstrap (`stats_boot.py`), leakage decomposition, broiler feature-table check, audit scripts |
| `code/turkey/` | Fine-tuning script for the individually identified turkey dataset |
| `code/gas_drift/` | Sensor-array drift experiment (supplementary task) |
| `turkey/` | Training logs of the turkey experiments, per seed |
| `logs/`, `results/` | Training logs (the `FINAL` line is the reported result), aggregate JSON result files and the leakage-audit output |
| `figures_en/` | English manuscript figures and the script that draws them |

## Data availability
No raw images, datasets, cached feature arrays (`*.npy`), per-image predictions or per-image index tables are redistributed here. All datasets are public and must be downloaded from their original sources; check each licence before use.

| Data | Source | Note |
|---|---|---|
| Chicken weight images | Hugging Face `xiannovoa/poultry-weight-dataset` (merged from Mendeley Data `zrs8kk9dvr`, CC BY 4.0, and the Roboflow Universe project "broiler live weight by semantic segmentation" by M. F. Abdelshafie, CC BY 4.0 per its project page) | 4,761 images in `labels.csv`. Dataset revision `789183841665f8af6882f3bfa958e28ea5cc34f2` (last modified 2026-03-28 on the Hub) is the one resolved when `results/leak_audit.txt` was produced. The dataset card states MIT, but the content derives from the two sources above, whose CC BY 4.0 licences require attribution. |
| Turkey RGB-D | Molins, Palazzetti & Casella (2026), Penn State Data Commons, doi:10.26208/mgqv-9y15 | No access constraints. The terms of use do not explicitly permit redistribution; they allow use on the user's own hardware and ask users to notify the data provider annually of value-adding work. Read the full metadata on the source page before reuse |
| Broiler feature table | https://github.com/GoldfishFive/MFF-GBDT (Li et al., 2023, *Animals* 13, 3721) | No licence stated; ask the authors before reuse. The repository revision that was used was not recorded. |
| Gas sensor drift | UCI Machine Learning Repository, dataset 270 | CC BY 4.0 |

Shared here: training logs, aggregate result JSON files, the leakage-audit output, and the code. Per-image test-set predictions (`pred_*_seed*.npz`) are not shared and are regenerated by running the scripts (see below). The per-image index table of the turkey data (`linked.csv`, read by `code/turkey/` and `stats_boot.py`) is not shared either; it links the source dataset's images to animal id, age and body weight, and no script in this repository builds it.

Not shared: the custom poultry detector weights used for cropping (`yolo_w/`, `yolo_v2/`). The frozen-backbone, ResNet18/ConvNeXt-T/DINOv2 fine-tuning and augmentation experiments do not read the crop arrays; only the detection-crop variants do.

## Reproducing
### Environment
Scripts were run on a 4-core CPU container (Python 3.13, PyTorch 2.16, timm, scikit-learn, Ultralytics 8.4). `pip install -r requirements.txt` installs the same main versions where pinned.

### Paths
The analysis, figure and turkey/gas-drift scripts read their folders from environment variables, with the original locations as defaults:

| Variable | Default | Used for |
|---|---|---|
| `CWB_WORKDIR` | `/home/user/work` | working folder with `data_hf/`, cached `*.npy` files and `report/` (the `run_*.sh` scripts `cd` into it) |
| `CWB_TURKEY` | `/home/user/turkey` | turkey data folder |
| `CWB_YOLO_W`, `CWB_YOLO_V2` | `/home/user/yolo_w`, `/home/user/yolo_v2` | custom detector folders (`weights/best.pt`) |
| `CWB_MFF` | `/home/user/mff/MFF-GBDT` | local copy of the MFF-GBDT repository |

Example: `CWB_WORKDIR=/data/cwb python code/analysis/audit_leak.py`. The fine-tuning scripts under `code/weight/` and `code/analysis/ft_weight_*.py` use relative paths and expect to be run from the working folder (`data_hf` is passed as an argument). `audit2.py` and `audit3.py` also need an internal report file that is not included.

### Order of steps
The order below follows the input and output files of each script (what it loads and saves). It has not been re-run end to end; the leakage audit (step 6) and feature extraction (step 2) were re-run for this README.
1. **Download data**: `python code/weight/dl_hf.py data_hf`
2. **ResNet50 features**: `python code/weight/weight_feat.py data_hf feats_resnet50.npy resnet50.a1_in1k`
3. **224x224 images**: `python code/weight/make_imgs224.py` (writes `imgs224.npy`)
4. **Scale filter**: the first fine-tuning script creates `imgs384x192.npy` (cache); then `python code/weight/clip_scale.py` writes `scale_score.npy` (images with score below 0.25 are kept)
5. **Input variants**: detection boxes `yolo_boxes.py` / `yolo_boxes_v2.py` then `make_crops.py` / `make_crops_v2.py`; segmentation `make_seg.py` (needs the custom YOLO weights, see above)
6. **Leakage audit**: `python code/analysis/audit_leak.py` (reads `feats_resnet50.npy`, `imgs224.npy`; output in `results/leak_audit.txt`)
7. **Frozen backbones**: `bash code/analysis/run_backbones.sh`, then `python code/analysis/eval_backbones.py`
8. **Fine-tuning, seeds 0, 1, 2** (each writes `pred_*_seed<k>.npz`): ResNet18 `code/weight/ft_weight_seed_pred.py`; segmentation inputs `ft_weight_seg.py`; full vs masked `ft_weight_all.py`; ConvNeXt-T `bash code/analysis/run_ft_bb.sh`; DINOv2 `bash code/analysis/run_ft_dino.sh`; augmentation `bash code/analysis/run_ft_aug.sh`
9. **Evaluation and statistics**: `eval_ft_convnext.py`, `eval_ft_dino.py`, `eval_aug.py`, `stats_boot.py` (cluster bootstrap), `audit2.py`, `audit3.py`, `geom_check.py`, `broiler_feat.py`. Note: `audit2.py` and `audit3.py` read tables from an internal Chinese-language report (`.docx`) that is not included in this repository, so they cannot be run as is.
10. **Other tasks**: `code/turkey/`, `code/gas_drift/`
11. **Figures**: `python figures_en/make_figures_en.py`

Seeds 0, 1, 2 define the weight-grouped splits (20% of distinct weight values as test set). Fine-tuning takes about 13, 47 and 60 minutes per seed for ResNet18, ConvNeXt-T and DINOv2 on this hardware.

### Which scripts produce the reported predictions?
The analysis and figure scripts read only these prediction files (not included; regenerate them with the script in the right column), so these are the scripts behind the reported numbers:

| Prediction files | Script |
|---|---|
| `pred_seed*.npz` | `code/weight/ft_weight_seed_pred.py` |
| `pred_segbox_seed*.npz`, `pred_segmask_seed*.npz` | `code/weight/ft_weight_seg.py` |
| `pred_allfull_seed*.npz`, `pred_allmask_seed*.npz` | `code/weight/ft_weight_all.py` |
| `pred_convnext_seed*.npz`, `pred_dino_seed*.npz` | `code/analysis/ft_weight_bb.py` |
| `pred_augnone_seed*.npz`, `pred_augstrong_seed*.npz` | `code/analysis/ft_weight_aug.py` |

The other fine-tuning variants (`ft_weight.py`, `_384`, `_crop`, `_cropv2`, `_noscale`, `_seed`) write logs under `logs/` but no prediction files that the analysis reads.

### Results map
Numbers follow the submitted manuscript.

| Manuscript item | File | Content | Produced by |
|---|---|---|---|
| Table 1 | `results/stats_boot_results.json` (keys `C_*`), `logs/stats_boot.log`; independent re-run in `results/leak_audit.txt` | Effect of the splitting protocol (random, duplicate-cluster, weight-grouped) | `stats_boot.py`, `audit_leak.py` |
| Table 2 | `results/backbones_results.json`, `results/ft_convnext_results.json`, `results/ft_dino_results.json`, `results/stats_boot_results.json` | Frozen and fine-tuned models, per seed, with bootstrap differences | `eval_backbones.py`, `eval_ft_convnext.py`, `eval_ft_dino.py`, `stats_boot.py` |
| Table 3 | `results/stats_boot_results.json` (keys `A_*`, `B_*`), `results/aug_results.json`, `logs/` | Input-processing variants and augmentation | `stats_boot.py`, `eval_aug.py` |
| Table 4 | `results/stats_boot_results.json` (keys `D_*`), `turkey/*.log` | Turkey images under three splitting protocols | `stats_boot.py`, `code/turkey/ft_turkey.py` |
| Table S1 (Supplementary) | `results/gas_drift_results.json`, `results/gas_results.txt` | Gas-sensor drift benchmark (separate task) | `code/gas_drift/` |
| Figure 1 | `figures_en/fig1_dataset.png` | Chicken weight dataset | `make_figures_en.py` |
| Figure 2 | `figures_en/fig5_protocols.png` | Effect of the evaluation protocol (chicken, turkey, broiler feature table) | `make_figures_en.py` |
| Figure 3 | `figures_en/fig4_model_comparison.png` | Test MAPE of all models | `make_figures_en.py` |
| Figure 4 | `figures_en/fig2_pred_vs_true.png` | Predicted versus true weight | `make_figures_en.py` |
| Figure 5 | `figures_en/fig3_bias_by_bin.png` | Bias and error by true-weight bin | `make_figures_en.py` |

The figure scripts need the prediction files, which are regenerated locally (they are not included). The file names in `figures_en/` keep an earlier numbering; the manuscript figure numbers above are authoritative.

## Licence and third-party terms
The code in this repository is released under the MIT licence (see `LICENSE`). Data and third-party models keep their own licences. YOLO11 weights/library are AGPL-3.0.

## Citation
The code and aggregate results are archived on Zenodo: https://doi.org/10.5281/zenodo.25859605 (see also `CITATION.cff`). If you use this code, please cite the preprint (not peer reviewed; the manuscript has been submitted to a journal):
Pan, R. (2027). *Leakage-aware benchmarking of single-image body-weight regression for chickens on public data: effects of backbone, input processing and evaluation protocol* (Submitted version, preprint). Zenodo. https://doi.org/10.5281/zenodo.25894586

## AI-assistance disclosure
Generative AI (Claude, Anthropic) was used in this work: to write the experiment and analysis code in this repository, to write the code that produces the figures (the figures are plotted by code from the experimental results), to write the documentation and helper files (this README, `requirements.txt`, `CITATION.cff`, `code/weight/make_imgs224.py`), to re-run the leakage audit and translate result labels into English, and to improve the language of the manuscript. The author reviewed and edited the AI-assisted output and is responsible for the content of this repository and of the associated manuscript.
