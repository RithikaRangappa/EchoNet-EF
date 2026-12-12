
# EchoNet-EF — Experimental Analysis

## 1. Project Objective

This project investigates video-based regression for estimating left ventricular ejection fraction (EF) from echocardiography videos using the EchoNet-Dynamic dataset.

Three approaches were evaluated:

1. Single-frame ResNet-18 baseline.
2. Temporal R3D-18 video model.
3. Class-balanced R3D-18 model.

The experiments examine overall prediction accuracy and performance across EF ranges.

## 2. Dataset

- Dataset: EchoNet-Dynamic
- Total videos: 10,030
- Training videos: 7,465
- Validation videos: 1,288
- Test videos: 1,277
- Target: Ejection Fraction (EF), expressed as a percentage.
- Original dataset splits were preserved.

### Dataset integrity checks

- No duplicate video filenames were found in the manifest.
- No video filenames appeared across multiple official splits.
- The supplied EF values were checked against the formula:

  EF = ((EDV - ESV) / EDV) × 100

- The maximum absolute difference between the calculated and supplied EF values was approximately 6.56 × 10⁻⁸.

The available manifest did not provide patient identifiers, so patient-level split independence could not be independently verified.

## 3. Experiment 01 — Single-Frame ResNet-18

### Objective

Establish an image-based baseline using transfer learning.

### Preprocessing

- Videos decoded using OpenCV.
- One middle frame extracted from each video.
- Frames converted from BGR to RGB.
- Images resized to 224 × 224.
- ImageNet normalization applied.
- Supplied EF used as the regression target.

### Architecture and training

- Backbone: ResNet-18.
- Pretrained weights: ImageNet.
- Regression head: Single output unit.
- Loss: L1 loss.
- Optimizer: Adam.
- Learning rate: 1 × 10⁻⁴.
- Batch size: 16.
- Training duration: 10 epochs.
- Best checkpoint selected using validation MAE.

### Test results

| Metric | Result |
|---|---:|
| MAE | 7.3997 |
| RMSE | 10.4250 |
| R² | 0.2729 |
| Mean prediction bias | +1.7256 |

The training-mean baseline achieved a test MAE of 9.0103.

### EF-group performance

| EF group | Samples | MAE | RMSE | Mean error |
|---|---:|---:|---:|---:|
| Below 40 | 160 | 20.1922 | 22.6048 | +19.5889 |
| 40–<55 | 241 | 8.9269 | 9.9863 | +6.9332 |
| ≥55 | 876 | 4.6430 | 6.1372 | -2.9698 |

### Findings

The single-frame model provided a useful baseline but struggled with lower EF values. Its predictions showed regression towards the central EF range, with substantial overestimation in the below-40 group.

## 4. Experiment 02 — Temporal R3D-18

### Objective

Investigate whether temporal information from echocardiography videos improves EF prediction.

### Preprocessing

- Videos decoded using OpenCV.
- 16 frames uniformly sampled across each video.
- Frames converted from BGR to RGB.
- Frames resized to 112 × 112.
- Kinetics-style channel normalization applied.
- Input tensor arranged as [C, T, H, W].

### Architecture and training

- Backbone: 3D ResNet-18 (R3D-18).
- Pretrained weights: Kinetics-400.
- Regression head: Single output unit.
- Optimizer: AdamW.
- Backbone learning rate: 1 × 10⁻⁵.
- Regression-head learning rate: 1 × 10⁻⁴.
- Weight decay: 1 × 10⁻⁴.
- Batch size: 2.
- Maximum training duration: 10 epochs.
- Learning-rate scheduling and early stopping used.
- Best checkpoint selected using validation MAE.

### Test results

| Metric | Result |
|---|---:|
| MAE | 5.3801 |
| RMSE | 7.2863 |
| R² | 0.6448 |
| Mean prediction bias | -0.1355 |

### EF-group performance

| EF group | Samples | MAE |
|---|---:|---:|
| Below 40 | 160 | 11.3875 |
| 40–<55 | 241 | 4.8919 |
| ≥55 | 876 | 4.4172 |

### Findings

The temporal model improved overall test performance compared with the single-frame ResNet-18 baseline.

The largest subgroup improvement was in the below-40 group, although substantial overestimation remained.

## 5. Experiment 03 — Class-Balanced R3D-18

### Objective

Investigate whether increasing the sampling representation of lower-EF examples improves performance across EF groups.

### Method

A weighted random sampler was introduced during training using inverse-square-root group-frequency weighting.

Training group counts:

| EF group | Training samples |
|---|---:|
| Below 40 | 948 |
| 40–<55 | 1,333 |
| ≥55 | 5,184 |

Approximate sampling proportions:

| EF group | Sampling proportion |
|---|---:|
| Below 40 | 22.1% |
| 40–<55 | 26.2% |
| ≥55 | 51.7% |

The validation and test distributions were not resampled.

The same R3D-18 architecture and training configuration were retained.

### Test results

| Metric | Result |
|---|---:|
| MAE | 5.3329 |
| RMSE | 7.1997 |
| R² | 0.6532 |
| Mean prediction bias | +0.2358 |

### EF-group performance

| EF group | Samples | MAE | RMSE | Mean error |
|---|---:|---:|---:|---:|
| Below 40 | 160 | 10.6596 | 12.5569 | +10.5446 |
| 40–<55 | 241 | 5.4367 | 6.7347 | +2.9733 |
| ≥55 | 876 | 4.3314 | 5.8554 | -2.4001 |

### Findings

Balanced sampling produced a small improvement in overall test MAE compared with the original R3D-18 model.

The below-40 and ≥55 groups improved, while the 40–<55 group became less accurate.

The low-EF group continued to show substantial overestimation.

## 6. Three-Model Comparison

### Overall test performance

| Model | MAE | RMSE | R² | Mean bias |
|---|---:|---:|---:|---:|
| ResNet-18 | 7.3997 | 10.4250 | 0.2729 | +1.7256 |
| R3D-18 | 5.3801 | 7.2863 | 0.6448 | -0.1355 |
| Balanced R3D-18 | **5.3329** | **7.1997** | **0.6532** | +0.2358 |

### Test MAE by EF group

| EF group | ResNet-18 | R3D-18 | Balanced R3D-18 |
|---|---:|---:|---:|
| Below 40 | 20.1922 | 11.3875 | **10.6596** |
| 40–<55 | 8.9269 | **4.8919** | 5.4367 |
| ≥55 | 4.6430 | 4.4172 | **4.3314** |

All three models were evaluated on the same 1,277 test videos in the same order.

### Interpretation

- Temporal R3D-18 substantially outperformed the single-frame baseline on overall test MAE.
- Balanced R3D-18 achieved the best overall test MAE and R² among the three models.
- Balanced sampling improved the below-40 subgroup MAE relative to the original R3D-18.
- The original R3D-18 performed better in the 40–<55 subgroup.
- The difference in overall MAE between the two R3D-18 models was small.

## 7. Key Limitations

1. The below-40 EF group remains the most challenging subgroup.
2. All models show overestimation in the below-40 group.
3. The balanced model's improvement over the original R3D-18 is modest.
4. The experiments use the official dataset splits, but patient-level independence could not be verified from the available manifest.
5. The video preprocessing uses uniform frame sampling and resizing; it does not reproduce every detail of the original EchoNet-Dynamic preprocessing pipeline.
6. Results are limited to this dataset and evaluation setup.
7. These models are research prototypes and are not validated for clinical diagnosis or decision-making.

## 8. Conclusion

The experiments show that temporal video modelling improved EF prediction compared with a single-frame image baseline.

The balanced R3D-18 model achieved the best overall test performance:

- MAE: 5.3329
- RMSE: 7.1997
- R²: 0.6532

However, overall performance does not tell the whole story. The model continues to overestimate EF in the reduced-EF subgroup, which remains an important limitation.

Further work should focus on improving low-EF estimation, calibration, robustness, and external validation.

## 9. Reproducibility and Artifacts

### Aggregate experiment results

- `results/metrics.csv`
- `results/experiments/dataset_split_audit.csv`
- `results/experiments/r3d18_training_history.csv`
- `results/experiments/r3d18_balanced_history.csv`
- `results/experiments/resnet18_ef_group_analysis.csv`
- `results/experiments/r3d18_ef_group_analysis.csv`
- `results/experiments/three_model_test_comparison.csv`
- `results/experiments/three_model_ef_group_comparison.csv`
- `results/experiments/validation_model_comparison.csv`

### Visualizations

- `results/plots/three_model_overall_comparison.png`
- `results/plots/three_model_ef_group_comparison.png`
- `results/plots/three_model_mae_comparison.png`
- `results/plots/three_model_rmse_comparison.png`
- `results/plots/r3d18_training_curves.png`
- `results/plots/r3d18_balanced_training_curves.png`
- `results/plots/balanced_r3d18_low_ef_analysis.png`

Model checkpoints and per-video prediction files are kept locally and are not included in the public repository.
