from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import torch
from tqdm import tqdm

from .utils import SegmentationMetrics, compute_segmentation_metrics


def _unpack_train_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, dict):
        return batch["image"], batch["mask"]
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return batch[0], batch[1]
    raise TypeError("Unsupported batch format for training/evaluation.")


def _extract_metadata(batch: Any, batch_size: int) -> dict[str, list[Any]]:
    metadata = {
        "image_path": [None] * batch_size,
        "mask_path": [None] * batch_size,
        "subject_id": [None] * batch_size,
        "augmentation": [None] * batch_size,
        "key": [None] * batch_size,
    }
    if not isinstance(batch, dict):
        return metadata

    for field in metadata:
        values = batch.get(field)
        if values is None:
            continue
        if isinstance(values, list):
            metadata[field] = values
        else:
            metadata[field] = [values] * batch_size
    return metadata


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch_index: int,
    total_epochs: int,
) -> float:
    model.train()
    running_loss = 0.0

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=f"Training {epoch_index + 1}/{total_epochs}",
        unit="batch",
    )

    for batch in progress:
        images, masks = _unpack_train_batch(batch)
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / max(len(dataloader), 1)


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    description: str = "Validation",
) -> tuple[SegmentationMetrics, pd.DataFrame]:
    model.eval()
    running_loss = 0.0
    image_rows: list[dict[str, Any]] = []

    progress = tqdm(
        dataloader,
        total=len(dataloader),
        desc=description,
        unit="batch",
    )

    with torch.no_grad():
        for batch_idx, batch in enumerate(progress):
            images, masks = _unpack_train_batch(batch)
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, masks)
            running_loss += loss.item()

            metadata = _extract_metadata(batch, batch_size=images.shape[0])
            for sample_idx in range(images.shape[0]):
                sample_metrics = compute_segmentation_metrics(
                    logits[sample_idx : sample_idx + 1],
                    masks[sample_idx : sample_idx + 1],
                    threshold=threshold,
                )
                row = {
                    "batch_index": batch_idx,
                    "sample_index": sample_idx,
                    "loss": float(loss.item()),
                    **sample_metrics,
                }
                for field, values in metadata.items():
                    row[field] = values[sample_idx]
                image_rows.append(row)

    results_df = pd.DataFrame(image_rows)
    mean_metrics = results_df.mean(numeric_only=True).to_dict() if len(results_df) > 0 else defaultdict(float)
    summary = SegmentationMetrics(
        loss=float(running_loss / max(len(dataloader), 1)),
        dice=float(mean_metrics.get("dice", 0.0)),
        jaccard=float(mean_metrics.get("jaccard", 0.0)),
        precision=float(mean_metrics.get("precision", 0.0)),
        recall=float(mean_metrics.get("recall", 0.0)),
        accuracy=float(mean_metrics.get("accuracy", 0.0)),
        n_images=int(len(results_df)),
    )
    return summary, results_df


def predict_logits(
    model: torch.nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        images = images.to(device, non_blocking=True)
        logits = model(images)
    return logits
