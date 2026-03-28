from __future__ import annotations

import re

import segmentation_models_pytorch as smp
import torch.nn as nn


def canonicalize_architecture_name(name: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "", name.lower())
    aliases = {
        "unetplusplus": "unetplusplus",
        "unetpp": "unetplusplus",
        "unet": "unet",
    }
    if value not in aliases:
        raise ValueError(f"Unsupported architecture: {name}")
    return aliases[value]


def build_model(
    architecture: str = "unetplusplus",
    encoder_name: str = "efficientnet-b4",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    architecture = canonicalize_architecture_name(architecture)

    if architecture == "unetplusplus":
        return smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    if architecture == "unet":
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    raise ValueError(f"Unsupported architecture: {architecture}")


def build_model_from_config(cfg: dict, for_inference: bool = False) -> nn.Module:
    model_cfg = cfg["model"]
    encoder_weights = None if for_inference else model_cfg.get("encoder_weights", "imagenet")
    return build_model(
        architecture=model_cfg["architecture"],
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=encoder_weights,
        in_channels=int(model_cfg.get("in_channels", 3)),
        classes=int(model_cfg.get("classes", 1)),
    )
