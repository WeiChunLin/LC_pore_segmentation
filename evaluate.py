from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.lc_pore_segmentation.dataset import LCPoreSegmentationDataset, make_records
from src.lc_pore_segmentation.engine import evaluate
from src.lc_pore_segmentation.losses import build_loss
from src.lc_pore_segmentation.model import build_model_from_config
from src.lc_pore_segmentation.utils import get_device, load_checkpoint, load_yaml_config, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LC pore segmentation model from a split CSV.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--pairs-csv", type=str, required=True, help="CSV created by train.py, e.g. test_pairs.csv")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    device = get_device()

    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    pairs_df = pd.read_csv(args.pairs_csv)
    dataset = LCPoreSegmentationDataset(
        records=make_records(pairs_df),
        image_size=int(data_cfg.get("image_size", 960)),
        apply_prefilter=bool(data_cfg.get("apply_prefilter", True)),
        prefilter_kernel_size=tuple(data_cfg.get("prefilter_kernel_size", [5, 5])),
        normalize_mean=data_cfg.get("normalize_mean", [0.5, 0.5, 0.5]),
        normalize_std=data_cfg.get("normalize_std", [0.5, 0.5, 0.5]),
        return_metadata=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model_from_config(cfg, for_inference=True).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)

    criterion = build_loss(
        name=str(train_cfg.get("loss", "bce")),
        dice_alpha=float(train_cfg.get("dice_alpha", 0.5)),
    )
    threshold = float(train_cfg.get("threshold", 0.5))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary, per_image_df = evaluate(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
        device=device,
        threshold=threshold,
        description="Evaluation",
    )

    per_image_df.to_csv(output_dir / "per_image_metrics.csv", index=False)
    save_json(summary.to_dict(), output_dir / "summary.json")
    print(summary.to_dict())


if __name__ == "__main__":
    main()
