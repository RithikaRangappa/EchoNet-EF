
# EchoNet-EF: Video-Based Ejection Fraction Prediction

A deep learning project for estimating left ventricular ejection fraction (EF) from echocardiography videos using spatial and spatiotemporal neural networks.

## Overview

Left ventricular ejection fraction is an important measure of cardiac function. This project investigates automated EF regression from echocardiographic video using transfer learning and temporal feature extraction.

Three models are implemented and evaluated:

- **ResNet-18:** Single-frame image-based baseline.
- **R3D-18:** Video-based spatiotemporal regression model.
- **Balanced R3D-18:** R3D-18 trained with weighted sampling to increase exposure to lower-EF examples.

The objective is to investigate whether temporal information improves EF prediction and whether balanced sampling improves performance across different EF ranges.

## Key Results

All models were evaluated on the same 1,277 test videos.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| ResNet-18 | 7.3997 | 10.4250 | 0.2729 |
| R3D-18 | 5.3801 | 7.2863 | 0.6448 |
| **Balanced R3D-18** | **5.3329** | **7.1997** | **0.6532** |

The balanced R3D-18 achieved a 27.9% lower test MAE than the ResNet-18 baseline.

These results suggest that spatiotemporal video modelling can improve EF regression compared with the single-frame baseline.

## Model Architecture

### 1. ResNet-18 baseline

- Pretrained ImageNet ResNet-18.
- Middle-frame sampling.
- Modified final fully connected layer for scalar regression.
- L1 loss for training.

### 2. R3D-18 temporal model

- Pretrained Kinetics-400 R3D-18.
- Uniform sampling of 16 frames per video.
- Input tensor: `[C, T, H, W]`.
- Spatial resolution: 112 × 112.
- Modified regression head for EF prediction.
- AdamW optimizer with separate learning rates for backbone and regression head.

### 3. Balanced R3D-18

The training dataset was divided into three EF groups:

- Below 40
- 40–55
- Above 55

WeightedRandomSampler with inverse-square-root class-frequency weighting was used to increase sampling of underrepresented EF groups.

The validation and test distributions were left unchanged.

## EF Subgroup Evaluation

Test MAE across EF ranges:

| EF Group | ResNet-18 | R3D-18 | Balanced R3D-18 |
|---|---:|---:|---:|
| Below 40 | 20.1922 | 11.3875 | **10.6596** |
| 40–55 | 8.9269 | **4.8919** | 5.4367 |
| Above 55 | 4.6430 | 4.4172 | **4.3314** |

Balanced R3D-18 achieved the lowest MAE in the below-40 and above-55 groups.

However, reduced-EF cases remain challenging. The balanced model overestimated EF in the below-40 group by an average of approximately 10.54 percentage points.

## Visual Results

### Training curves

**Original R3D-18**

![R3D-18 Training Curves](results/plots/r3d18_training_curves.png)

**Balanced R3D-18**

![Balanced R3D-18 Training Curves](results/plots/r3d18_balanced_training_curves.png)

### Model comparison

![Overall Model Comparison](results/plots/three_model_overall_comparison.png)

![EF Group Comparison](results/plots/three_model_ef_group_comparison.png)

### Prediction analysis

![Actual vs Predicted EF](results/plots/balanced_r3d18_actual_vs_predicted.png)

![Error Distribution](results/plots/balanced_r3d18_error_distribution.png)

![Low EF Analysis](results/plots/balanced_r3d18_low_ef_analysis.png)

## Dataset

This project uses the **EchoNet-Dynamic** dataset.

The dataset contains echocardiography videos and associated cardiac measurements.

Dataset source: Stanford AIMI — EchoNet-Dynamic.

Reference publication:

Ouyang et al. (2020). *Video-based AI for beat-to-beat assessment of cardiac function*. Nature.

Dataset access and usage are subject to the original dataset's terms and data-use agreement.

The dataset is not included in this repository.

## Data Processing

- Echocardiography videos decoded using OpenCV.
- Uniform temporal sampling for video-based models.
- Frames resized to 112 × 112 for R3D-18.
- ImageNet/Kinetics-style channel normalization.
- EF used as the continuous regression target.
- Official TRAIN, VAL and TEST split labels retained.

## Repository Structure

```text
EchoNet-EF/
│
├── docs/
│   └── analysis.md
│
├── results/
│   ├── experiments/
│   ├── plots/
│   └── metrics.csv
│
├── src/
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── video_dataset.py
│   ├── video_models.py
│   ├── train_video.py
│   ├── train_video_balanced.py
│   ├── evaluate_video.py
│   ├── analyze_results.py
│   ├── analyze_video_results.py
│   ├── compare_validation.py
│   ├── compare_test_models.py
│   └── create_visualizations.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/RithikaRangappa/EchoNet-EF.git
cd EchoNet-EF
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Obtain EchoNet-Dynamic through its official distribution process.

Configure the dataset paths in the training and evaluation scripts:

```python
CSV_PATH = "/path/to/echo-data/FileList.csv"
VIDEO_DIR = "/path/to/echo-data/Videos"
```

Do not upload the original dataset or restricted video files to this repository.

## Running the Project

Single-frame baseline:

```bash
python -m src.train
python -m src.evaluate
```

Temporal R3D-18:

```bash
python -m src.train_video
python -m src.evaluate_video
```

Balanced temporal model:

```bash
python -m src.train_video_balanced
```

Generate visualisations:

```bash
python -m src.create_visualizations
```

## Limitations

- Reduced-EF predictions remain less accurate than predictions in higher-EF ranges.
- The model exhibits overestimation in the below-40 EF group.
- Performance is evaluated on the dataset's predefined test split.
- Further investigation is needed into generalisation across institutions, scanners and patient populations.
- This is a research project and is not intended for clinical diagnosis or treatment decisions.

## Future Work

- Improve regression performance for reduced-EF cases.
- Investigate temporal sampling strategies.
- Explore alternative spatiotemporal architectures.
- Evaluate calibration and uncertainty estimation.
- Investigate external validation and domain generalisation.

## Acknowledgements

This project uses the EchoNet-Dynamic dataset and builds upon publicly available pretrained architectures from PyTorch and Torchvision.

## Author

**Rithika Rangappa**

Computer Science and Engineering

GitHub: [RithikaRangappa](https://github.com/RithikaRangappa)
