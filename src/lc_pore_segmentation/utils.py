from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, recall_score


@dataclass
class SegmentationMetrics:
    loss: float
    dice: float
    jaccard: float
    precision: float
    recall: float
    accuracy: float
    n_images: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


class EarlyStopping:
    def __init__(self, tolerance: int = 8, min_delta: float = 0.0, mode: str = "min") -> None:
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'.")
        self.tolerance = tolerance
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.early_stop = False

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        improved = (value < self.best - self.min_delta) if self.mode == "min" else (value > self.best + self.min_delta)
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.tolerance:
                self.early_stop = True
        return self.early_stop


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# optional backward-compatible alias
def set_seed(seed: int = 42) -> None:
    seed_everything(seed)


def load_yaml_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config at {path} must parse to a dictionary.")
    return config


# backward-compatible alias
def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    return load_yaml_config(path)


def save_yaml_config(config: dict[str, Any], output_path: str | os.PathLike[str]) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def save_json(data: dict[str, Any], output_path: str | os.PathLike[str]) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).reshape(-1).detach().cpu().numpy().astype(np.uint8)
    targets_np = targets.reshape(-1).detach().cpu().numpy().astype(np.uint8)

    return {
        "dice": float(f1_score(targets_np, preds, average="binary", zero_division=0)),
        "jaccard": float(jaccard_score(targets_np, preds, average="binary", zero_division=0)),
        "precision": float(precision_score(targets_np, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(targets_np, preds, average="binary", zero_division=0)),
        "accuracy": float(accuracy_score(targets_np, preds)),
    }


def load_checkpoint(
    checkpoint_path: str | os.PathLike[str],
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
):
    ckpt = torch.load(checkpoint_path, map_location=map_location)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    if model is not None:
        model.load_state_dict(state_dict, strict=True)

    if optimizer is not None and isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    return ckpt


def save_checkpoint(
    path: str | os.PathLike[str],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int | None = None,
    best_metric: float | None = None,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if epoch is not None:
        payload["epoch"] = epoch
    if best_metric is not None:
        payload["best_metric"] = best_metric
    if config is not None:
        payload["config"] = config
    if extra is not None:
        payload["extra"] = extra

    torch.save(payload, path)