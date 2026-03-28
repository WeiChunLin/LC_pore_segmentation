from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

ImageFile.LOAD_TRUNCATED_IMAGES = True

DEFAULT_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass(frozen=True)
class PairRecord:
    image_path: str
    mask_path: str
    subject_id: str
    augmentation: str = "none"
    key: str = ""


def _normalize_suffix(suffix: str) -> str:
    return suffix if suffix.startswith("_") or suffix == "" else f"_{suffix}"


def normalize_image_key(filename: str, image_suffix: str = "_Clean") -> str:
    stem = Path(filename).stem
    suffix = _normalize_suffix(image_suffix)
    if suffix:
        stem = re.sub(fr"{re.escape(suffix)}$", "", stem)
    return stem


def normalize_mask_key(filename: str, mask_suffix: str = "_bin_segm_truth") -> str:
    stem = Path(filename).stem
    suffix = _normalize_suffix(mask_suffix)
    if suffix:
        stem = re.sub(fr"{re.escape(suffix)}$", "", stem)
    return stem


def subject_id_from_filename(filename: str) -> str:
    return Path(filename).name.split("_", 1)[0]


def _iter_supported_files(directory: str | Path, image_extensions: Sequence[str] | None = None) -> list[Path]:
    directory = Path(directory)
    exts = {ext.lower() for ext in (image_extensions or DEFAULT_IMAGE_EXTENSIONS)}
    return [path for path in sorted(directory.iterdir()) if path.is_file() and path.suffix.lower() in exts]


def build_pair_dataframe(
    image_dir: str,
    mask_dir: str,
    image_suffix: str = "_Clean",
    mask_suffix: str = "_bin_segm_truth",
    image_extensions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Create a robust image-mask pairing table using normalized keys."""
    image_map = {
        normalize_image_key(path.name, image_suffix=image_suffix): path
        for path in _iter_supported_files(image_dir, image_extensions=image_extensions)
    }
    mask_map = {
        normalize_mask_key(path.name, mask_suffix=mask_suffix): path
        for path in _iter_supported_files(mask_dir, image_extensions=image_extensions)
    }

    image_keys = set(image_map.keys())
    mask_keys = set(mask_map.keys())

    missing_in_masks = sorted(image_keys - mask_keys)
    missing_in_images = sorted(mask_keys - image_keys)

    if missing_in_masks or missing_in_images:
        msg = ["Image and mask file names do not match after normalization."]
        if missing_in_masks:
            msg.append(f"Missing masks for: {missing_in_masks[:10]}")
        if missing_in_images:
            msg.append(f"Missing images for: {missing_in_images[:10]}")
        raise ValueError(" ".join(msg))

    rows: list[dict[str, Any]] = []
    for key in sorted(image_keys):
        image_path = image_map[key]
        mask_path = mask_map[key]
        rows.append(
            {
                "key": key,
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "image_name": image_path.name,
                "mask_name": mask_path.name,
                "subject_id": subject_id_from_filename(image_path.name),
            }
        )

    if not rows:
        raise ValueError(f"No valid image/mask pairs found in {image_dir} and {mask_dir}.")

    return pd.DataFrame(rows)


def create_fold_splits(
    pair_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[list[str], list[str]]]:
    """Subject-level K-fold split."""
    subject_ids = sorted(pair_df["subject_id"].unique())
    if len(subject_ids) < n_splits:
        raise ValueError(
            f"n_splits={n_splits} requires at least {n_splits} unique subjects, "
            f"but found {len(subject_ids)}."
        )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_subjects: list[tuple[list[str], list[str]]] = []
    for train_idx, test_idx in kf.split(subject_ids):
        train_subjects = [subject_ids[i] for i in train_idx]
        test_subjects = [subject_ids[i] for i in test_idx]
        fold_subjects.append((train_subjects, test_subjects))
    return fold_subjects


def create_train_val_test_split(
    pair_df: pd.DataFrame,
    fold_index: int = 0,
    n_splits: int = 5,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create subject-level train/val/test splits."""
    folds = create_fold_splits(pair_df, n_splits=n_splits, random_state=random_state)
    if fold_index < 0 or fold_index >= len(folds):
        raise ValueError(f"fold_index must be in [0, {len(folds)-1}], got {fold_index}.")

    train_subjects, test_subjects = folds[fold_index]
    train_subjects, val_subjects = train_test_split(
        train_subjects,
        test_size=val_size,
        train_size=1.0 - val_size,
        random_state=random_state,
        shuffle=True,
    )

    train_df = pair_df[pair_df["subject_id"].isin(train_subjects)].reset_index(drop=True)
    val_df = pair_df[pair_df["subject_id"].isin(val_subjects)].reset_index(drop=True)
    test_df = pair_df[pair_df["subject_id"].isin(test_subjects)].reset_index(drop=True)
    return train_df, val_df, test_df


def make_image_transform(
    image_size: int = 960,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(list(mean), list(std)),
        ]
    )


def make_mask_transform(image_size: int = 960) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ]
    )


def apply_mean_filter_and_mask(image: Image.Image, kernel_size: tuple[int, int] = (5, 5)) -> Image.Image:
    image_np = np.array(image)
    mean_filtered_image = cv2.blur(image_np, kernel_size)
    masked_image = np.minimum(image_np, mean_filtered_image)
    return Image.fromarray(masked_image)


class LCPoreSegmentationDataset(Dataset):
    """Dataset for supervised binary pore segmentation."""

    def __init__(
        self,
        records: Sequence[PairRecord],
        image_size: int = 960,
        apply_prefilter: bool = True,
        prefilter_kernel_size: tuple[int, int] = (5, 5),
        normalize_mean: Sequence[float] = (0.5, 0.5, 0.5),
        normalize_std: Sequence[float] = (0.5, 0.5, 0.5),
        return_metadata: bool = False,
    ) -> None:
        self.records = list(records)
        self.image_transform = make_image_transform(image_size=image_size, mean=normalize_mean, std=normalize_std)
        self.mask_transform = make_mask_transform(image_size=image_size)
        self.apply_prefilter = apply_prefilter
        self.prefilter_kernel_size = tuple(prefilter_kernel_size)
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.records)

    def _augment(
        self,
        image: Image.Image,
        mask: Image.Image,
        augmentation: str,
    ) -> tuple[Image.Image, Image.Image]:
        if augmentation == "none":
            return image, mask
        if augmentation == "hflip":
            return TF.hflip(image), TF.hflip(mask)
        if augmentation == "vflip":
            return TF.vflip(image), TF.vflip(mask)
        if augmentation == "hvflip":
            return TF.hflip(TF.vflip(image)), TF.hflip(TF.vflip(mask))
        raise ValueError(f"Unknown augmentation: {augmentation}")

    def __getitem__(self, idx: int):
        record = self.records[idx]

        image = Image.open(record.image_path).convert("L")
        mask = Image.open(record.mask_path).convert("L")

        if self.apply_prefilter:
            image = apply_mean_filter_and_mask(image, kernel_size=self.prefilter_kernel_size)

        image, mask = self._augment(image, mask, record.augmentation)

        image_tensor = self.image_transform(image)
        mask_tensor = self.mask_transform(mask)
        mask_tensor = (mask_tensor > 0).float()

        if not self.return_metadata:
            return image_tensor, mask_tensor

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": record.image_path,
            "mask_path": record.mask_path,
            "subject_id": record.subject_id,
            "augmentation": record.augmentation,
            "key": record.key,
        }


class InferenceImageDataset(Dataset):
    """Dataset for image-only inference."""

    def __init__(
        self,
        image_paths: Sequence[str],
        image_size: int = 960,
        apply_prefilter: bool = True,
        prefilter_kernel_size: tuple[int, int] = (5, 5),
        normalize_mean: Sequence[float] = (0.5, 0.5, 0.5),
        normalize_std: Sequence[float] = (0.5, 0.5, 0.5),
    ) -> None:
        self.image_paths = list(image_paths)
        self.image_transform = make_image_transform(image_size=image_size, mean=normalize_mean, std=normalize_std)
        self.apply_prefilter = apply_prefilter
        self.prefilter_kernel_size = tuple(prefilter_kernel_size)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("L")
        if self.apply_prefilter:
            image = apply_mean_filter_and_mask(image, kernel_size=self.prefilter_kernel_size)
        image_tensor = self.image_transform(image)
        return image_path, image_tensor


def expand_records_for_training(
    pair_df: pd.DataFrame,
    augmentations: Sequence[str] | None = None,
) -> list[PairRecord]:
    augmentations = list(augmentations or ["none", "hflip", "vflip", "hvflip"])
    records: list[PairRecord] = []
    for row in pair_df.itertuples(index=False):
        for aug in augmentations:
            records.append(
                PairRecord(
                    image_path=row.image_path,
                    mask_path=row.mask_path,
                    subject_id=row.subject_id,
                    augmentation=aug,
                    key=getattr(row, "key", ""),
                )
            )
    return records


def make_records(pair_df: pd.DataFrame) -> list[PairRecord]:
    return [
        PairRecord(
            image_path=row.image_path,
            mask_path=row.mask_path,
            subject_id=row.subject_id,
            augmentation="none",
            key=getattr(row, "key", ""),
        )
        for row in pair_df.itertuples(index=False)
    ]


def collect_inference_images(
    image_dir: str,
    image_extensions: Sequence[str] | None = None,
) -> list[str]:
    return [str(path) for path in _iter_supported_files(image_dir, image_extensions=image_extensions)]
