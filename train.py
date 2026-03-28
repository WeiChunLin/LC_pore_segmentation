from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

from src.lc_pore_segmentation.dataset import (
    LCPoreSegmentationDataset,
    build_pair_dataframe,
    create_train_val_test_split,
    expand_records_for_training,
    make_records,
)
from src.lc_pore_segmentation.engine import evaluate, train_one_epoch
from src.lc_pore_segmentation.losses import build_loss
from src.lc_pore_segmentation.model import build_model_from_config
from src.lc_pore_segmentation.utils import (
    EarlyStopping,
    get_device,
    load_checkpoint,
    load_yaml_config,
    save_checkpoint,
    save_json,
    save_yaml_config,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LC pore segmentation model.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--image-dir", type=str, default=None)
    parser.add_argument("--mask-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--fold-index", type=int, default=None)
    return parser.parse_args()


def build_resolved_config(args: argparse.Namespace) -> dict:
    cfg = deepcopy(load_yaml_config(args.config))
    if args.fold_index is not None:
        cfg["split"]["fold_index"] = args.fold_index
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_resolved_config(args)

    image_dir = args.image_dir
    mask_dir = args.mask_dir
    if not image_dir or not mask_dir:
        raise ValueError("Both --image-dir and --mask-dir are required for training.")

    split_cfg = cfg["split"]
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    early_cfg = cfg.get("early_stopping", {})

    seed_everything(int(train_cfg.get("seed", 42)))
    device = get_device()

    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    default_output_dir = cfg.get("paths", {}).get(
        "default_output_dir",
        f"outputs/experiments/fold{split_cfg['fold_index']}",
    )
    output_dir = Path(args.output_dir or default_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_yaml_config(cfg, output_dir / "resolved_config.yaml")

    pair_df = build_pair_dataframe(
        image_dir=image_dir,
        mask_dir=mask_dir,
        image_suffix=data_cfg.get("image_suffix", "_Clean"),
        mask_suffix=data_cfg.get("mask_suffix", "_bin_segm_truth"),
        image_extensions=data_cfg.get("image_extensions"),
    )
    train_df, val_df, test_df = create_train_val_test_split(
        pair_df=pair_df,
        fold_index=int(split_cfg.get("fold_index", 0)),
        n_splits=int(split_cfg.get("n_splits", 5)),
        val_size=float(split_cfg.get("val_size", 0.2)),
        random_state=int(split_cfg.get("random_state", 42)),
    )

    train_df.to_csv(output_dir / "train_pairs.csv", index=False)
    val_df.to_csv(output_dir / "val_pairs.csv", index=False)
    test_df.to_csv(output_dir / "test_pairs.csv", index=False)

    split_summary = {
        "n_total_images": int(len(pair_df)),
        "n_total_subjects": int(pair_df["subject_id"].nunique()),
        "n_train_images": int(len(train_df)),
        "n_val_images": int(len(val_df)),
        "n_test_images": int(len(test_df)),
        "n_train_subjects": int(train_df["subject_id"].nunique()),
        "n_val_subjects": int(val_df["subject_id"].nunique()),
        "n_test_subjects": int(test_df["subject_id"].nunique()),
    }
    save_json(split_summary, output_dir / "split_summary.json")

    common_dataset_kwargs = {
        "image_size": int(data_cfg.get("image_size", 960)),
        "apply_prefilter": bool(data_cfg.get("apply_prefilter", True)),
        "prefilter_kernel_size": tuple(data_cfg.get("prefilter_kernel_size", [5, 5])),
        "normalize_mean": data_cfg.get("normalize_mean", [0.5, 0.5, 0.5]),
        "normalize_std": data_cfg.get("normalize_std", [0.5, 0.5, 0.5]),
    }

    train_dataset = LCPoreSegmentationDataset(
        records=expand_records_for_training(train_df, augmentations=data_cfg.get("train_augmentations")),
        return_metadata=False,
        **common_dataset_kwargs,
    )
    val_dataset = LCPoreSegmentationDataset(
        records=make_records(val_df),
        return_metadata=True,
        **common_dataset_kwargs,
    )
    test_dataset = LCPoreSegmentationDataset(
        records=make_records(test_df),
        return_metadata=True,
        **common_dataset_kwargs,
    )

    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model_from_config(cfg, for_inference=False).to(device)
    criterion = build_loss(
        name=str(train_cfg.get("loss", "bce")),
        dice_alpha=float(train_cfg.get("dice_alpha", 0.5)),
    )
    optimizer = Adam(model.parameters(), lr=float(train_cfg.get("lr", 1e-3)))
    scheduler = StepLR(
        optimizer,
        step_size=int(train_cfg.get("step_size", 8)),
        gamma=float(train_cfg.get("gamma", 0.5)),
    )
    early_stopping = EarlyStopping(
        tolerance=int(early_cfg.get("tolerance", 8)),
        min_delta=float(early_cfg.get("min_delta", 0.0)),
        mode="min",
    )

    threshold = float(train_cfg.get("threshold", 0.5))
    best_val_dice = -1.0
    history: list[dict[str, float | int]] = []

    for epoch in range(int(train_cfg.get("epochs", 50))):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch_index=epoch,
            total_epochs=int(train_cfg.get("epochs", 50)),
        )

        val_summary, val_per_image = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            description=f"Validation {epoch + 1}/{int(train_cfg.get('epochs', 50))}",
        )

        row = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            **{f"val_{k}": v for k, v in val_summary.to_dict().items()},
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)

        save_checkpoint(
            output_dir / "last_model.pth",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch + 1,
            best_metric=best_val_dice,
            config=cfg,
            extra={"selection_metric": "last"},
        )

        print(
            f"Epoch {epoch + 1}/{int(train_cfg.get('epochs', 50))} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_summary.loss:.4f} | "
            f"val_dice={val_summary.dice:.4f}"
        )

        if val_summary.dice > best_val_dice:
            best_val_dice = val_summary.dice
            save_checkpoint(
                output_dir / "best_model_by_dice.pth",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                best_metric=best_val_dice,
                config=cfg,
                extra={"selection_metric": "dice"},
            )
            val_per_image.to_csv(output_dir / "best_val_per_image_metrics.csv", index=False)

        scheduler.step()

        if early_stopping.step(val_summary.loss):
            print(f"Early stopping triggered at epoch {epoch + 1}.")
            break

    load_checkpoint(output_dir / "best_model_by_dice.pth", model=model, map_location=device)
    test_summary, test_per_image = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        threshold=threshold,
        description="Test",
    )

    test_per_image.to_csv(output_dir / "test_per_image_metrics.csv", index=False)
    save_json(test_summary.to_dict(), output_dir / "test_summary.json")
    print("Final test summary:", test_summary.to_dict())


if __name__ == "__main__":
    main()
