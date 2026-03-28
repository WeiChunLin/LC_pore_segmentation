# LC Pore Segmentation (OCT En Face)

## Overview
This project provides a deep learning pipeline for segmenting lamina cribrosa (LC) pores from OCT en face images using a U-Net++-based architecture. The goal is to enable robust and reproducible structural analysis of LC morphology for ophthalmic research.

This repository is designed for research use, with modular training, evaluation, and inference scripts, and supports pretrained model usage.

---

## Important Notes

- **No raw data included**: Clinical OCT images and masks are NOT included due to privacy and compliance constraints.
- **Model weights tracked with Git LFS**: Large pretrained models are stored using Git LFS and must be pulled accordingly.

To fetch model weights:
```bash
git lfs pull
```

---

## Project Structure

```
LC_pore_segmentation/
├── configs/
├── data/
│   ├── raw/
│   │   ├── images/
│   │   └── masks/
│   ├── processed/
│   └── predict_images/
├── outputs/
│   └── pretrained/
├── src/
├── train.py
├── evaluate.py
└── predict.py
```

---

## Data Format

### Images
- Format: `.png` or `.jpg`
- Resolution: consistent (e.g., 960×960)
- Example:
```
data/raw/images/
    case001.png
    case002.png
```

### Masks
- Binary masks (0 = background, 1 = LC pore)
- Same filename as image
- Example:
```
data/raw/masks/
    case001.png
    case002.png
```

---

## Training

```bash
python train.py --config configs/lc_pore_effb4_unetpp_960.yaml
```

---

## Evaluation

```bash
python evaluate.py --config configs/lc_pore_effb4_unetpp_960.yaml
```

---

## Prediction / Inference

```bash
python predict.py \
    --model outputs/pretrained/EffB4_Unet++_3CH_Filter5x5_fold1_960_Feb2025.pth \
    --input_dir data/predict_images \
    --output_dir outputs/predictions
```

---

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## License

This project is licensed under the MIT License.
