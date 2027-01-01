# chicken-weight-benchmark

Code, logs and prediction files for the study *Leakage-aware benchmarking of single-image body-weight regression for chickens on public data: effects of backbone, input processing and evaluation protocol* (Ryan Pan; manuscript in preparation).

All results are **exploratory benchmarks** (three random seeds, weight-grouped splits, cluster bootstrap intervals). They should not be read as the performance of any product.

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

## Not included
Raw images, datasets and cached feature arrays (`*.npy`). Download them from the sources below and check their licences first.

| Data | Source | Note |
|---|---|---|
| Chicken weight images | Hugging Face `xiannovoa/poultry-weight-dataset` (merged from Mendeley Data `zrs8kk9dvr` and a Roboflow Universe project) | Repository card states MIT, but the content derives from the two sources; check their licences before commercial use |
| Turkey RGB-D | Molins, Palazzetti & Casella (2026), Penn State Data Commons, doi:10.26208/mgqv-9y15 | Use the licence on the original source page |
| Broiler feature table | https://github.com/GoldfishFive/MFF-GBDT (Li et al., 2023, *Animals* 13, 3721) | No licence stated; ask the authors before reuse |
| Gas sensor drift | UCI Machine Learning Repository, dataset 270 | CC BY 4.0 |

## Reproducing
Scripts were run on a 4-core CPU container (Python 3.13, PyTorch 2.16, timm, scikit-learn, Ultralytics 8.4). Paths are hard-coded to `/home/user/work/` (data in `data_hf/`, cached features in the same folder); edit the path constants at the top of each script. Seeds 0, 1, 2 define the weight-grouped splits (20% of distinct weight values as test set). Fine-tuning takes about 13, 47 and 60 minutes per seed for ResNet18, ConvNeXt-T and DINOv2 on this hardware.

Note: the YOLO11 weights/library are AGPL-3.0; the custom poultry detector weights are not included.

## Licence
The code in this repository is released under the MIT licence (see `LICENSE`). Data and third-party models keep their own licences.
