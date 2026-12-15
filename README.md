# EchoNet-EF: Video-Based Ejection Fraction Prediction

An experimental deep-learning project that implements and evaluates established image- and video-based regression models for estimating left ventricular ejection fraction (EF) from echocardiography videos.

**This project does not introduce a new neural-network architecture.** It evaluates pretrained ResNet-18 and R3D-18 backbones with project-specific data loading, EF regression heads, training procedures, balanced sampling, and subgroup analysis. R3D-18 is an established architecture; it is also listed among the models evaluated in the original EchoNet-Dynamic project.

## Dataset

This project uses **EchoNet-Dynamic**, a dataset of 10,030 echocardiography videos with associated cardiac measurements. The experiments preserve the dataset's supplied TRAIN, VAL, and TEST split labels:

| Split | Videos |
|---|---:|
| Train | 7,465 |
| Validation | 1,288 |
| Test | 1,277 |
| **Total** | **10,030** |

**Dataset access:** Obtain the dataset only through the [official EchoNet-Dynamic project page](https://echonet.github.io/dynamic/) and follow its access process and data-use agreement. The dataset is distributed subject to a non-commercial data-use agreement; users are responsible for reviewing and complying with the applicable terms.

**Data handling in this repository:** No EchoNet-Dynamic videos, extracted frames, patient images, screenshots, private download links, or per-video prediction files are included. The repository contains source code, aggregate experiment metrics, and aggregate plots only. Do not commit, upload, redistribute, or link to dataset files or patient-derived imagery.

## What was implemented and evaluated

Three experimental pipelines were built and evaluated:

1. **Single-frame ResNet-18 baseline**
   - ImageNet-pretrained torchvision ResNet-18.
   - One middle frame sampled from each video and resized to 224 × 224.
   - Classification head replaced with a single-output EF regression head.
   - L1 loss and Adam optimizer.

2. **Temporal R3D-18**
   - Kinetics-400-pretrained torchvision R3D-18.
   - 16 frames uniformly sampled from each video and resized to 112 × 112.
   - Classification head replaced with a single-output EF regression head.
   - L1 loss and AdamW optimizer, with separate learning rates for the backbone and regression head.

3. **Class-balanced R3D-18**
   - Same R3D-18 backbone and video input pipeline.
   - WeightedRandomSampler with inverse-square-root EF-group-frequency weighting during training.
   - Validation and test distributions were not resampled.

These are implementations and experimental comparisons using established architectures and pretrained weights, not new architecture contributions.

## Test-set results

All three models were evaluated on the same **1,277 videos** from the official test split.

| Model | MAE (EF percentage points) | RMSE | R² |
|---|---:|---:|---:|
| ResNet-18 (single frame) | 7.3997 | 10.4250 | 0.2729 |
| R3D-18 (16-frame video) | 5.3801 | 7.2863 | 0.6448 |
| **Balanced R3D-18** | **5.3329** | **7.1997** | **0.6532** |

The balanced R3D-18 achieved the lowest overall test MAE in these experiments. Its improvement over the unbalanced R3D-18 was small (5.3801 to 5.3329), so the result should not be overstated.

### Test MAE by EF subgroup

The analytical bins used in the code are EF < 40, 40 ≤ EF < 55, and EF ≥ 55.

| Actual EF group | ResNet-18 | R3D-18 | Balanced R3D-18 |
|---|---:|---:|---:|
| EF < 40 | 20.1922 | 11.3875 | **10.6596** |
| 40 ≤ EF < 55 | 8.9269 | **4.8919** | 5.4367 |
| EF ≥ 55 | 4.6430 | 4.4172 | **4.3314** |

The balanced model's mean prediction error in the EF < 40 subgroup was **+10.5446 EF percentage points**, indicating substantial overestimation. The middle subgroup also became less accurate than with the unbalanced R3D-18. Overall metrics therefore do not capture all subgroup limitations.

## Visual results

The figures below show aggregate experiment results; they do not contain patient video frames.

### Training curves

![R3D-18 training curves](results/plots/r3d18_training_curves.png)

![Balanced R3D-18 training curves](results/plots/r3d18_balanced_training_curves.png)

### Model comparison

![Overall model comparison](results/plots/three_model_overall_comparison.png)

![EF subgroup comparison](results/plots/three_model_ef_group_comparison.png)

### Prediction analysis

![Balanced R3D-18 actual versus predicted EF](results/plots/balanced_r3d18_actual_vs_predicted.png)

![Balanced R3D-18 error distribution](results/plots/balanced_r3d18_error_distribution.png)

![Balanced R3D-18 low-EF analysis](results/plots/balanced_r3d18_low_ef_analysis.png)

## Reproducibility

### Requirements

- Python 3
- PyTorch and Torchvision
- NumPy, Pandas, OpenCV, scikit-learn, and Matplotlib

Install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset configuration

After obtaining the dataset through its official distribution process, configure the local paths in the training and evaluation scripts:

```python
CSV_PATH = "/path/to/echo-data/FileList.csv"
VIDEO_DIR = "/path/to/echo-data/Videos"
```

The dataset itself is not downloaded by these scripts and is not stored in this repository.

### Run experiments

```bash
# Single-frame baseline
python -m src.train
python -m src.evaluate

# Temporal R3D-18
python -m src.train_video

# Class-balanced R3D-18
python -m src.train_video_balanced

# Evaluation and visualizations
python -m src.evaluate_video
python -m src.create_visualizations
```

The evaluation script currently loads the balanced R3D-18 checkpoint. The ResNet-18 and original R3D-18 test results are retained in the aggregate comparison artifacts.

## Limitations

- EF < 40 remains the most challenging subgroup, with substantial positive prediction bias.
- The balanced model's overall improvement over the original R3D-18 is modest, and its MAE is worse in the 40 ≤ EF < 55 subgroup.
- The experiments use the predefined dataset splits. The available manifest did not provide patient identifiers, so patient-level split independence could not be independently verified.
- The video pipeline uses uniform frame sampling and direct resizing; it does not claim to reproduce every preprocessing detail of the original EchoNet-Dynamic pipeline.
- Evaluation on this dataset does not establish generalization to other institutions, scanners, or patient populations.
- This is a research/learning project, not a clinically validated system. It must not be used for diagnosis or treatment decisions.

## Dataset and paper acknowledgement

The dataset and research context are from the Stanford EchoNet-Dynamic project:

- [Official EchoNet-Dynamic project and dataset access page](https://echonet.github.io/dynamic/)
- [Original source repository](https://github.com/echonet/dynamic)
- Ouyang et al. (2020), [“Video-based AI for beat-to-beat assessment of cardiac function”](https://doi.org/10.1038/s41586-020-2145-8), *Nature*.

This repository's source code was written for this project using PyTorch/Torchvision APIs. No source code from Stanford's `echonet/dynamic` repository was copied or adapted in the reviewed implementation. The dataset and the original Stanford software are separate works and remain subject to their own terms.

## License

The MIT license in this repository applies **only to the original project code authored for EchoNet-EF**. It does not grant rights to the EchoNet-Dynamic dataset, third-party pretrained weights, or dependencies. Those materials remain subject to their respective licenses and data-use terms. See [LICENSE](LICENSE).

## Author

**Rithika Rangappa**  
Computer Science and Engineering  
[GitHub](https://github.com/RithikaRangappa)
