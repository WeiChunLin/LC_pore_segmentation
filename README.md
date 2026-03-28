# LC Pore Segmentation

PyTorch repository for binary lamina cribrosa pore segmentation using a config-driven pipeline.

## Current canonical experiment

- Architecture: **Unet++**
- Encoder: **EfficientNet-B4**
- Input: **grayscale converted to 3 channels**
- Image size: **960 x 960**
- Pre-filter: **5 x 5 mean blur + pixel-wise min(original, blurred)**
- Task: **binary segmentation**

The canonical configuration is stored in:

```text
configs/lc_pore_effb4_unetpp_960.yaml
```

## Repository layout

```text
LC_pore_segmentation/
├── configs/
│   └── lc_pore_effb4_unetpp_960.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── predict_images/
├── outputs/
│   ├── pretrained/
│   ├── predictions_test/
│   └── experiments/
├── src/
│   └── lc_pore_segmentation/
│       ├── __init__.py
│       ├── dataset.py
│       ├── engine.py
│       ├── losses.py
│       ├── model.py
│       └── utils.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

## Installation

From the project root:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

## Data organization

### Training data

Place images and masks in separate folders. File matching is done by normalized stem.

Expected naming pattern:

- image: `Case001_Scan01_Clean.png`
- mask: `Case001_Scan01_bin_segm_truth.png`

The config currently assumes:

- image suffix: `_Clean`
- mask suffix: `_bin_segm_truth`

### Prediction data

Place novel images in:

```text
data/predict_images/
```

## Train

Example:

```powershell
python train.py --config .\configs\lc_pore_effb4_unetpp_960.yaml --image-dir .\data\raw\images --mask-dir .\data\raw\masks --output-dir .\outputs\experiments\fold0
```

Saved artifacts include:

- `resolved_config.yaml`
- `train_pairs.csv`
- `val_pairs.csv`
- `test_pairs.csv`
- `training_history.csv`
- `best_model_by_dice.pth`
- `best_val_per_image_metrics.csv`
- `test_per_image_metrics.csv`
- `test_summary.json`

## Evaluate

Example:

```powershell
python evaluate.py --config .\configs\lc_pore_effb4_unetpp_960.yaml --pairs-csv .\outputs\experiments\fold0\test_pairs.csv --checkpoint .\outputs\experiments\fold0\best_model_by_dice.pth --output-dir .\outputs\experiments\fold0_eval
```

Outputs:

- `per_image_metrics.csv`
- `summary.json`

## Predict

Example with a pretrained notebook checkpoint:

```powershell
python predict.py --config .\configs\lc_pore_effb4_unetpp_960.yaml --image-dir .\data\predict_images --checkpoint .\outputs\pretrained\EffB4_Unet++_3CH_Filter5x5_fold1_960_Feb2025.pth --output-dir .\outputs\predictions_test
```

Outputs:

- `*_predicted_mask.png`
- `predictions_manifest.csv`

If you also want probability maps:

```powershell
python predict.py --config .\configs\lc_pore_effb4_unetpp_960.yaml --image-dir .\data\predict_images --checkpoint .\outputs\pretrained\EffB4_Unet++_3CH_Filter5x5_fold1_960_Feb2025.pth --output-dir .\outputs\predictions_test --save-probability-map
```

## Reproducibility notes

The config is now the single source of truth for:

- architecture and encoder
- image size
- grayscale-to-3-channel conversion
- normalization mean and std
- pre-filter usage and kernel size
- subject-level split settings
- batch size, learning rate, epochs, and threshold

Inference and evaluation instantiate the model with `encoder_weights=None` before loading the trained checkpoint. This avoids confusion when using an already trained checkpoint.

## Clinical imaging and privacy

Do **not** commit any of the following to GitHub:

- raw OCT or fundus images
- segmentation masks derived from patient data
- CSV exports containing patient identifiers or visit identifiers
- screenshots from the EHR
- filenames that contain MRNs, encounter IDs, or other direct identifiers

Recommended `.gitignore` entries:

```gitignore
/data/raw/
/data/processed/
/data/predict_images/
/outputs/
*.pth
*.pt
*.ckpt
*.csv
```

For publications and handoff, document preprocessing explicitly:

1. image modality and acquisition source
2. grayscale conversion
3. mean-filter and masking rule
4. resize target
5. normalization
6. train/val/test split strategy at the subject level
7. augmentation policy

## Notes on old notebook checkpoints

This repo supports both checkpoint styles:

- raw `state_dict`
- wrapped checkpoint dict with `model_state_dict`

That means your notebook-trained file:

```text
EffB4_Unet++_3CH_Filter5x5_fold1_960_Feb2025.pth
```

can be loaded directly for inference as long as the config matches the original model assumptions.
