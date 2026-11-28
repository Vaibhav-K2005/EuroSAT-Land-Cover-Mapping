# Crop and Land-Cover Mapping from Sentinel-2

Multispectral satellite image classification, spectral band ablation and qualitative geographical transfer using EuroSAT and Sentinel-2 imagery over Ludhiana, Punjab, India.

**98.74% test accuracy · 0.9871 macro F1 · 27,000 images · 7 trained configurations**

Computer Vision Open Challenge — P56 | Thapar Institute of Engineering & Technology

## Overview

This project investigates how visible, near-infrared (NIR) and shortwave-infrared (SWIR) information affects land-cover classification. A lightweight CNN and a modified ResNet18 are trained on EuroSAT multispectral patches. The trained ResNet models are subsequently applied to a Sentinel-2 scene over Ludhiana to explore geographical transfer and spatial prediction consistency.

### Objectives

- Compare RGB and multispectral land-cover classification.
- Evaluate spectral band subsets using a consistent dataset split.
- Quantify individual band reliance and class-specific classification errors.
- Produce qualitative land-cover maps, confidence maps and model-disagreement maps over a Punjab study area.

## Dataset

EuroSAT contains 27,000 labelled 64 × 64 multispectral patches across ten classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River and SeaLake.

| Split | Images | Proportion |
|---|---:|---:|
| Training | 18,900 | 70% |
| Validation | 4,050 | 15% |
| Test | 4,050 | 15% |

A fixed stratified random split (seed 42) is shared across experiments. Channel-wise normalization statistics are calculated from training images only. Random horizontal and vertical flips and 90-degree rotations are applied during training only.

Dataset reference: [EuroSAT](https://github.com/phelber/EuroSAT).

## Spectral configurations

The multispectral channel order used by this implementation is B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A.

| Configuration | Channels | Sentinel-2 bands |
|---|---:|---|
| RGB | 3 | B04, B03, B02 |
| RGB + NIR | 4 | RGB + B08 |
| RGB + NIR + SWIR | 6 | RGB + B08, B11, B12 |
| Surface-sensitive subset | 10 | B02–B08, B11, B12, B8A |
| All | 13 | All channels |

The surface-sensitive subset excludes coastal aerosol, water vapour and cirrus bands (B01, B09, B10). Its name describes band selection, not atmospheric correction or Level-2A surface reflectance.

## Methodology

```mermaid
flowchart TD
    A[EuroSAT multispectral patches] --> B[Stratified split]
    B --> C[Training-only normalization]
    C --> D[Spectral band selection]
    D --> E[CNN and ResNet18 training]
    E --> F[Validation macro F1 checkpoint selection]
    F --> G[Held-out test evaluation]
    F --> H[Sentinel-2 patch inference]
    G --> I[Ablation and error analysis]
    H --> J[Land-cover and disagreement maps]
```

The baseline CNN uses four convolutional blocks with 32, 64, 128 and 256 channels, batch normalization, ReLU and max pooling, followed by global average pooling and a fully connected classifier. ResNet18 is trained from scratch with a configurable input convolution (3 × 3, stride 1), no initial max pooling and a ten-class output layer.

Training uses cross-entropy loss, AdamW (initial learning rate 0.001, weight decay 0.0001), batch size 64, up to 30 epochs, validation macro-F1-based learning rate scheduling and early stopping. CUDA mixed precision is enabled when available.

## Experimental results

| Model | Bands | Accuracy (%) | Macro F1 | Weighted F1 | Parameters | Forward ms/image | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| CNN RGB | 3 | 95.7778 | 0.956901 | 0.957605 | 423,082 | 0.4809 | 28 |
| CNN All | 13 | 98.4198 | 0.983736 | 0.984198 | 425,962 | 0.3213 | 30 |
| ResNet18 RGB | 3 | 97.9259 | 0.978646 | 0.979242 | 11,173,962 | 0.7757 | 29 |
| ResNet18 RGB+NIR | 4 | 98.0000 | 0.979421 | 0.980021 | 11,174,538 | 0.7889 | 20 |
| ResNet18 RGB+NIR+SWIR | 6 | 98.4938 | 0.984372 | 0.984952 | 11,175,690 | 0.8034 | 30 |
| **ResNet18 Surface** | **10** | **98.7407** | **0.987116** | **0.987418** | 11,177,994 | 0.8442 | 28 |
| ResNet18 All | 13 | 98.6173 | 0.985863 | 0.986180 | 11,179,722 | 0.8631 | 30 |

Inference measurements are batched FP32 forward-pass times on an RTX 4060 Laptop GPU, excluding preprocessing and data transfer. They are not end-to-end single-image latency measurements.

![Accuracy comparison](results/comparison/accuracy_comparison.png)

![Per-class F1 comparison](results/comparison/classwise_f1_heatmap.png)

![Spectral ablation](results/comparison/spectral_ablation.png)

The 10-band model achieved the highest observed test accuracy, with 3,999 correct predictions out of 4,050. The CNN reduced its error count from 171 to 64 with multispectral inputs (62.57% relative reduction). The 10-band ResNet reduced errors from 84 to 51 relative to RGB (39.29%). The small difference between 10 and 13 bands does not establish statistical superiority across training runs.

## Hardware and computational cost

- Laptop: HP Omen Transcend 14
- CPU: Intel Core Ultra 7 155H
- GPU: NVIDIA RTX 4060 Laptop GPU (8 GB VRAM)
- RAM: 16 GB
- Operating system: Windows 11
- Python: 3.10.11
- PyTorch: 2.6.0+cu124
- CUDA: 12.4
- Random seed: 42
- Batch size: 64
- Maximum epochs: 30

| Experiment | Training epoch time (min) |
|---|---:|
| CNN RGB | 19.50 |
| CNN All | 20.28 |
| ResNet18 RGB | 28.50 |
| ResNet18 RGB+NIR | 22.48 |
| ResNet18 RGB+NIR+SWIR | 29.90 |
| ResNet18 Surface | 25.07 |
| ResNet18 All | 23.55 |
| Total | 169.28 |

Total measured epoch time was approximately 2.82 hours,
excluding dataset preparation and separate evaluation.

Source: results/comparison/experiment_comparison.csv

## Band importance

Permutation analysis on the validation split uses the full 13-band ResNet18. Each band is independently shuffled across images, preserving its internal spatial structure while disrupting correspondence with other channels. Five repetitions per band give 65 perturbation evaluations.

| Band | Mean macro F1 decrease |
|---|---:|
| B02 (Blue) | 0.517912 |
| B12 (SWIR2) | 0.509675 |
| B08 (NIR) | 0.456211 |
| B10 (Cirrus) | 0.027626 |

![Permutation band importance](results/band_importance/band_importance.png)

These values measure reliance of one trained model under artificial perturbations, not the causal value of a band or the expected effect of retraining without it.

## Error analysis

| ResNet configuration | RGB errors corrected | New errors | Net improvement |
|---|---:|---:|---:|
| RGB + NIR | 54 | 51 | 3 |
| RGB + NIR + SWIR | 60 | 37 | 23 |
| Surface-sensitive | 58 | 25 | 33 |
| All | 63 | 35 | 28 |

Nine test images were misclassified by all five ResNet models. The full-band model made 20 errors with confidence at least 90%. AnnualCrop and PermanentCrop were prominent confusion pairs.

![Paired model comparison](results/error_analysis/paired_model_comparison.png)

![Multispectral improvements](results/error_analysis/multispectral_improvements.png)

## Geographical transfer: Ludhiana, Punjab

A Sentinel-2 Level-1C scene dated 18 October 2026 covers approximately 22.38 × 18.71 km of Ludhiana and surrounding agricultural areas, including the Sutlej river. The aligned 13-band raster is 2226 × 1871 pixels in UTM zone 43N (EPSG:32643), with approximately 10 m pixel spacing. Reflectance values are scaled by 10,000 to approximate the EuroSAT input scale before training-statistic normalization.

The five ResNet configurations are applied using 64 × 64 patches. Non-overlapping inference produces 924 valid patch predictions. Overlapping inference uses stride 16 and probability averaging, producing 15,780 classified output cells per model at approximately 160 m spacing. The underlying classification context remains approximately 640 m; this is not pixel-level segmentation.

![Ludhiana land-cover map](results/sentinel2/resnet18_rgb_nir_swir_stride16/land_cover_comparison.png)

![Comparison of overlapping maps](results/sentinel2/overlap_comparison/combined_land_cover_maps.png)

![Spatial disagreement](results/sentinel2/overlap_comparison/spatial_disagreement_map.png)

All five models agree on 38.53% of common valid cells, while at least three agree on 92.55%. These are agreement measures, not accuracy estimates. No labelled geographical ground truth or verified cloud mask is available. Predicted class proportions should not be interpreted as measured crop acreage.

## Repository structure

```text
EuroSAT-Land-Cover-Mapping/
├── src/                    # Preparation, models, training, evaluation, mapping
├── dataset/
│   ├── splits/             # Fixed split manifests and class mapping
│   ├── normalization/      # Training channel statistics
│   ├── EuroSAT_MS/          # Local dataset (not committed)
│   └── sentinel2/           # Local raw and processed imagery
├── models/                 # Local checkpoints (not committed)
├── results/                # Metrics, figures and prediction outputs
├── check_setup.py
├── requirements.txt
└── README.md
```

## Installation

Tested on Windows 11, Python 3.10, PyTorch 2.6.0, torchvision 0.21.0, CUDA 12.4 and an NVIDIA RTX 4060 Laptop GPU (8 GB).

From the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
```

For CPU-only installation, replace the PyTorch installation command with:

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

Download the multispectral TIFF version of EuroSAT separately and arrange the ten class directories under `dataset/EuroSAT_MS/`. Preserve the channel order documented above. Raw datasets and model checkpoints are not bundled; checkpoints can be recreated by training.


## Pretrained checkpoints

All seven trained model checkpoints are available through
[GitHub Releases v1.0.0](https://github.com/Vaibhav-K2005/EuroSAT-Land-Cover-Mapping/releases/tag/v1.0.0).

The combined download size is 216.81 MiB.

These lightweight checkpoints retain the original model weights
and evaluation metadata. Optimizer, scheduler and gradient
scaler states have been removed, reducing storage by 66.64%.

All exported model weights were verified for exact equality
with the original trained checkpoints.

### Download checkpoints

Run the following from the repository root in PowerShell:

```powershell
$base = "https://github.com/Vaibhav-K2005/EuroSAT-Land-Cover-Mapping/releases/download/v1.0.0"

$experiments = @(
    "baseline_cnn_rgb",
    "baseline_cnn_all",
    "resnet18_rgb",
    "resnet18_rgb_nir",
    "resnet18_rgb_nir_swir",
    "resnet18_surface_bands",
    "resnet18_all"
)

foreach ($experiment in $experiments) {
    New-Item -ItemType Directory -Force "models/$experiment" | Out-Null
    Invoke-WebRequest -Uri "$base/$experiment.pth" `
        -OutFile "models/$experiment/best_model.pth"
}
```

After installing dependencies and preparing the EuroSAT dataset,
evaluate the downloaded checkpoints:

```powershell
python src/evaluate_experiments.py
python src/compare_experiments.py
python src/plot_comparison.py
```

These checkpoints are intended for inference and evaluation,
not resuming optimizer training.

For training from scratch using `bash run_all.sh`, use a
separate fresh clone without downloaded checkpoints.

## One-command reproduction

After installing the dependencies and downloading the
multispectral EuroSAT dataset, run the following command
from a fresh clone:

```bash
bash run_all.sh
```

The script regenerates dataset splits, training normalization,
trains all seven model configurations, evaluates the checkpoints,
generates the main comparison table and figures, and performs
failure analysis.

Main output:
`results/comparison/experiment_comparison.csv`

Execution logs are saved in `reproduction_logs/`.

All benchmark experiments use random seed 42.
The seed is explicitly printed during reproduction.

The script supports Windows virtual environments through WSL
and native Linux Python environments.

Run in a fresh clone to avoid overwriting existing checkpoints.
Fixed seeds do not guarantee bitwise-identical CUDA results.
Full second-machine reproduction verification is pending.

## Reproducing experiments

Use the supplied split manifests and normalization statistics for the original benchmark. To regenerate them if needed:

```powershell
python src/split_dataset.py
python src/compute_normalization.py
python src/test_dataloader.py
```

Train the seven configurations:

```powershell
python src/train.py --architecture baseline_cnn --bands rgb
python src/train.py --architecture baseline_cnn --bands all
python src/train.py --architecture resnet18 --bands rgb
python src/train.py --architecture resnet18 --bands rgb_nir
python src/train.py --architecture resnet18 --bands rgb_nir_swir
python src/train.py --architecture resnet18 --bands surface_bands
python src/train.py --architecture resnet18 --bands all
```

Evaluate the saved checkpoints and generate analyses:

```powershell
python src/evaluate_experiments.py
python src/compare_experiments.py
python src/plot_comparison.py
python src/band_importance.py
python src/error_analysis.py
```

For individual evaluation, use `python src/evaluate.py --run-name resnet18_surface_bands`.

For geographical mapping, obtain the aligned Level-1C raw bands for the study area and place them in `dataset/sentinel2/raw/`, matching the input filenames expected by the preprocessing script.

```powershell
python src/inspect_sentinel2.py
python src/preprocess_sentinel2.py
$bands = 'rgb','rgb_nir','rgb_nir_swir','surface_bands','all'
foreach ($b in $bands) {
    python src/predict_sentinel2.py --run-name "resnet18_$b"
    python src/predict_sentinel2_overlap.py --run-name "resnet18_$b" --stride 16
}
python src/compare_sentinel2.py
python src/compare_sentinel2_overlap.py
```

Run reproduction commands in a separate working copy if preserving existing checkpoints and results. Exact metrics and timing can vary across hardware and training runs.

## Changes from the original proposal

The original proposal planned three-seed experiments,
paired bootstrap intervals, negative controls and
band-group removal experiments.

The implemented study differs in the following ways:

- The planned 70/10/20 split was replaced by a fixed
  70/15/15 stratified split.
- Each configuration was trained once using seed 42
  instead of three independent seeds.
- Progressive spectral addition was used alongside
  atmospheric-band removal.
- The pretrained benchmark reproduction, noise-channel
  control and several planned negative controls were
  not completed.
- Paired bootstrap intervals and seed-variance analysis
  have not yet been completed.
- A custom lightweight CNN was added as a baseline.
- Individual spectral-band permutation importance
  was implemented.
- Punjab mapping was extended to five spectral
  configurations and overlapping spatial inference.
- Local reference-map agreement was not evaluated.

The original hypothesis thresholds have not been changed.
The observed RGB-to-13-band macro-F1 improvement is
consistent with the proposed small aggregate gain,
but statistical resolution across seeds is unavailable.

The original research gates were only partially completed.
The findings are therefore reported as single-seed
empirical observations rather than statistically
confirmed spectral effects.

## Limitations and future work

- Random stratified splits do not guarantee geographically independent samples.
- Each configuration was trained once; variation across seeds is not quantified.
- EuroSAT-to-Ludhiana transfer is qualitative and subject to geographical, seasonal and sensor-processing domain shift.
- Softmax confidence is not calibrated geographical accuracy.
- Overlapping patch inference improves output sampling density, not verified spatial accuracy.
- Future work includes labelled regional validation, geographically independent splits, repeated training, calibration and an interactive frontend.

## References

- Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019. [Dataset and paper links](https://github.com/phelber/EuroSAT).
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [Paper](https://arxiv.org/abs/1512.03385).
- [Copernicus Sentinel-2 mission](https://sentinels.copernicus.eu/web/sentinel/missions/sentinel-2).

Third-party datasets and imagery remain subject to their respective terms. No project-wide open-source license is asserted here.


## Credits and acknowledgements

- EuroSAT dataset and benchmark:
  https://github.com/phelber/EuroSAT
- EuroSAT dataset record:
  https://doi.org/10.5281/zenodo.7711810
- ResNet architecture: He et al., CVPR 2016.
- ResNet18 implementation: PyTorch torchvision.
  https://github.com/pytorch/vision
- Sentinel-2 imagery: Copernicus Sentinel-2 mission.
- Supporting libraries: PyTorch, NumPy, pandas,
  scikit-learn, Rasterio, Matplotlib and Seaborn.

ResNet18 models were trained from scratch.
No pretrained model checkpoints were used.

## AI assistance declaration

OpenAI ChatGPT was used for experimental planning,
code generation, implementation guidance, debugging,
data analysis, interpretation and documentation.

AI-generated code and suggestions were incorporated
into the project. The reported numerical results
were obtained from executed experiments rather than
generated by an AI language model.

The team is responsible for verifying the implementation,
reported results and scientific conclusions.

