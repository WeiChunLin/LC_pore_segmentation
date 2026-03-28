from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.lc_pore_segmentation.dataset import InferenceImageDataset, collect_inference_images
from src.lc_pore_segmentation.engine import predict_logits
from src.lc_pore_segmentation.model import build_model_from_config
from src.lc_pore_segmentation.utils import get_device, load_checkpoint, load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on novel LC images.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--save-probability-map", action="store_true")
    return parser.parse_args()


def _to_uint8_mask(mask_tensor: torch.Tensor) -> Image.Image:
    mask = (mask_tensor.squeeze().numpy() * 255.0).clip(0, 255).astype("uint8")
    return Image.fromarray(mask)


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    device = get_device()

    data_cfg = cfg["data"]
    infer_cfg = cfg.get("inference", {})
    image_paths = collect_inference_images(args.image_dir, image_extensions=data_cfg.get("image_extensions"))
    if len(image_paths) == 0:
        raise ValueError(f"No supported images found in: {args.image_dir}")

    dataset = InferenceImageDataset(
        image_paths=image_paths,
        image_size=int(data_cfg.get("image_size", 960)),
        apply_prefilter=bool(data_cfg.get("apply_prefilter", True)),
        prefilter_kernel_size=tuple(data_cfg.get("prefilter_kernel_size", [5, 5])),
        normalize_mean=data_cfg.get("normalize_mean", [0.5, 0.5, 0.5]),
        normalize_std=data_cfg.get("normalize_std", [0.5, 0.5, 0.5]),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(infer_cfg.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(infer_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model_from_config(cfg, for_inference=True).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)
    model.eval()

    threshold = float(args.threshold if args.threshold is not None else infer_cfg.get("threshold", 0.5))
    save_probability_map = bool(args.save_probability_map or infer_cfg.get("save_probability_map", False))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for image_paths_batch, images in dataloader:
        logits = predict_logits(model=model, images=images, device=device)
        probs = torch.sigmoid(logits).cpu()
        preds = (probs > threshold).float()

        for img_path, prob, pred in zip(image_paths_batch, probs, preds):
            image_stem = Path(img_path).stem
            pred_path = output_dir / f"{image_stem}_predicted_mask.png"
            _to_uint8_mask(pred).save(pred_path)

            row = {
                "input_image": str(img_path),
                "predicted_mask": str(pred_path),
            }

            if save_probability_map:
                prob_path = output_dir / f"{image_stem}_probability_map.png"
                _to_uint8_mask(prob).save(prob_path)
                row["probability_map"] = str(prob_path)

            rows.append(row)

    pd.DataFrame(rows).to_csv(output_dir / "predictions_manifest.csv", index=False)
    print(f"Saved predictions to: {output_dir}")


if __name__ == "__main__":
    main()
