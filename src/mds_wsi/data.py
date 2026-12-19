"""WSI dataset loading, patient-level stratified CV, sliding-window patching, and augmentations."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset
from torchvision import transforms

TARGET_LABELS: tuple[str, str] = ("anemia", "MDS")

# Normalization constants used in MDS_timm.ipynb
NORM_MEAN = tuple(x / 255.0 for x in (125.3, 123.0, 113.9))
NORM_STD = tuple(x / 255.0 for x in (63.0, 62.1, 66.7))


def _to_binary_int(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.upper()
        .map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "YES": 1, "NO": 0})
    )
    if mapped.isna().any():
        return pd.to_numeric(series, errors="raise").astype(int)
    return mapped.astype(int)


def load_patient_table(csv_path: str | Path) -> pd.DataFrame:
    """Load patient metadata CSV (`ID, age, MDS, anemia`) and compute median-age stratum."""
    df = pd.read_csv(csv_path)
    required = {"ID", "age", "MDS", "anemia"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Patient CSV is missing required columns {sorted(missing)}.")

    df = df.copy()
    df["ID"] = df["ID"].astype(str).str.strip()
    df["age"] = pd.to_numeric(df["age"], errors="raise")
    for col in TARGET_LABELS:
        df[col] = _to_binary_int(df[col])
    df["age_med"] = (df["age"] > df["age"].median()).astype(int)
    df = df.set_index("ID", drop=False)
    return df


def extract_patient_id(path: str | Path) -> str:
    """Extract patient ID prefix from `<patientID>_<mag>_<view>.jpg/png`."""
    name = Path(path).stem
    match = re.match(r"^([^_]+)_", name)
    return match.group(1) if match else name


def list_image_files(image_root: str | Path) -> list[Path]:
    root = Path(image_root)
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def split_patients_stratified(
    patient_df: pd.DataFrame,
    image_paths: list[Path],
    n_splits: int = 3,
    seed: int = 0,
) -> tuple[list[list[tuple[Path, int, int]]], list[list[tuple[Path, int, int]]]]:
    """Patient-level stratified k-fold split stratified by cMDS label and median-age group.

    Matches Section 2.2 of Kaji et al. (2025): splits are stratified jointly by `(MDS, age_med)`.
    Falls back to stratifying by `MDS` alone when a 4-way stratum has fewer than `n_splits` patients.
    """
    present_ids = sorted({extract_patient_id(p) for p in image_paths if extract_patient_id(p) in patient_df.index})
    if len(present_ids) < n_splits:
        raise ValueError(
            f"Found only {len(present_ids)} matching patients for n_splits={n_splits}."
        )
    sub_df = patient_df.loc[present_ids]

    joint_strata = sub_df["MDS"].to_numpy() * 2 + sub_df["age_med"].to_numpy()
    _, counts = np.unique(joint_strata, return_counts=True)
    if np.min(counts) >= n_splits:
        strata = joint_strata
    else:
        mds_strata = sub_df["MDS"].to_numpy()
        _, mds_counts = np.unique(mds_strata, return_counts=True)
        strata = mds_strata if np.min(mds_counts) >= n_splits else np.zeros(len(sub_df), dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_folds: list[list[tuple[Path, int, int]]] = []
    test_folds: list[list[tuple[Path, int, int]]] = []

    id_array = sub_df["ID"].to_numpy()
    for train_idx, test_idx in skf.split(id_array, strata):
        train_set = set(id_array[train_idx])
        test_set = set(id_array[test_idx])
        tr_items: list[tuple[Path, int, int]] = []
        te_items: list[tuple[Path, int, int]] = []
        for p in image_paths:
            pid = extract_patient_id(p)
            if pid not in patient_df.index:
                continue
            anemia_val = int(patient_df.loc[pid, "anemia"])
            mds_val = int(patient_df.loc[pid, "MDS"])
            if pid in train_set:
                tr_items.append((p, anemia_val, mds_val))
            elif pid in test_set:
                te_items.append((p, anemia_val, mds_val))
        train_folds.append(tr_items)
        test_folds.append(te_items)

    return train_folds, test_folds


def split_sliding_window(
    im: Image.Image,
    height: int,
    width: int,
    overlap: float = 0.5,
) -> tuple[list[Image.Image], list[list[int]]]:
    """Extract overlapping sub-images via a sliding window."""
    img_w, img_h = im.size
    step_y = max(1, int(round((1.0 - overlap) * height)))
    step_x = max(1, int(round((1.0 - overlap) * width)))

    if img_h <= height or img_w <= width:
        resized = im.resize((max(img_w, width), max(img_h, height)), Image.Resampling.BILINEAR)
        left = (resized.width - width) // 2
        top = (resized.height - height) // 2
        return [resized.crop((left, top, left + width, top + height))], [[left, top, left + width, top + height]]

    ys = list(range(0, img_h - height, step_y))
    xs = list(range(0, img_w - width, step_x))
    if not ys:
        ys = [0]
    if not xs:
        xs = [0]

    patches: list[Image.Image] = []
    locs: list[list[int]] = []
    for y in ys:
        for x in xs:
            patches.append(im.crop((x, y, x + width, y + height)))
            locs.append([x, y, x + width, y + height])
    return patches, locs


def simulate_fat_droplets(
    img: Image.Image,
    max_cut_area: float = 0.2,
    rng: random.Random | None = None,
    fill_rgb: tuple[int, int, int] = (233, 233, 233),
) -> Image.Image:
    """Simulate bone marrow fat droplets by masking random light ellipses on an image."""
    if max_cut_area <= 0:
        return img
    gen = rng if rng is not None else random
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    target_ratio = max_cut_area * gen.uniform(0.0, max_cut_area)
    area = 0.0
    min_r = max(2, min(w, h) // 16)
    max_r = max(min_r + 1, min(w, h) // 4)
    while area < target_ratio * w * h:
        x = gen.randint(0, w - 1)
        y = gen.randint(0, h - 1)
        rx = gen.randint(min_r, max_r)
        ry = gen.randint(min_r, max_r)
        draw.ellipse((x, y, x + 2 * rx, y + 2 * ry), fill=fill_rgb, outline=fill_rgb)
        area += np.pi * rx * ry
    return out


def select_mask_channels(img: Image.Image, active_channels: list[int] | None) -> Image.Image:
    """Zero out inactive channels in 3-channel `[NC, Nucleus, RBC]` mask PNGs."""
    rgb = img.convert("RGB")
    if active_channels is None:
        return rgb
    arr = np.array(rgb, copy=True)
    for ch in range(3):
        if ch not in active_channels:
            arr[:, :, ch] = 0
    return Image.fromarray(arr)


class WSIPatchDataset(Dataset):
    """Sliding-window WSI crop dataset with channel masking and stochastic augmentations."""

    def __init__(
        self,
        records: list[tuple[Path, int, int]],
        active_channels: list[int] | None = None,
        use_anemia: bool = True,
        training_mode: str = "val",
        resize: tuple[int, int] | None = (640, 362),
        crop_size: int = 224,
        overlap: float = 0.5,
        repeat: int = 1,
        max_cut_area: float = 0.5,
        color_jitter: float = 0.3,
        seed: int = 42,
    ) -> None:
        self.training_mode = training_mode
        self.use_anemia = bool(use_anemia)
        self.repeat = int(repeat) if training_mode != "val" else 1
        self.max_cut_area = float(max_cut_area)
        self.crop_size = int(crop_size)
        self.rng = random.Random(seed)

        self.filenames: list[str] = []
        self.patient_ids: list[str] = []
        self.patches: list[Image.Image] = []
        self.locs: list[list[int]] = []
        raw_labels: list[tuple[int, int]] = []
        raw_ext: list[list[float]] = []

        for path, anemia_flag, mds_flag in records:
            with Image.open(path) as raw_im:
                im = select_mask_channels(raw_im, active_channels)
            if resize is not None:
                im = im.resize(resize, Image.Resampling.LANCZOS)

            pid = extract_patient_id(path)
            ext_vec = [float(anemia_flag)] if self.use_anemia else []

            if training_mode == "random":
                self.filenames.append(str(path))
                self.patient_ids.append(pid)
                self.patches.append(im)
                self.locs.append([0, 0, im.width, im.height])
                raw_labels.append((anemia_flag, mds_flag))
                raw_ext.append(ext_vec)
            elif training_mode == "crop":
                win_size = int(round(crop_size * 1.2))
                crops, locs = split_sliding_window(im, win_size, win_size, overlap=overlap)
                for crop_im, loc in zip(crops, locs, strict=True):
                    self.filenames.append(str(path))
                    self.patient_ids.append(pid)
                    self.patches.append(crop_im)
                    self.locs.append(loc)
                    raw_labels.append((anemia_flag, mds_flag))
                    raw_ext.append(ext_vec)
            elif training_mode == "val":
                crops, locs = split_sliding_window(im, crop_size, crop_size, overlap=overlap)
                for crop_im, loc in zip(crops, locs, strict=True):
                    self.filenames.append(str(path))
                    self.patient_ids.append(pid)
                    self.patches.append(crop_im)
                    self.locs.append(loc)
                    raw_labels.append((anemia_flag, mds_flag))
                    raw_ext.append(ext_vec)
            else:
                raise ValueError(f"Unsupported training_mode {training_mode!r}.")

        self.labels = torch.tensor(raw_labels, dtype=torch.long)
        self.external = (
            torch.tensor(raw_ext, dtype=torch.float32)
            if self.use_anemia
            else torch.zeros((len(raw_labels), 0), dtype=torch.float32)
        )
        self.num_base = len(self.patches)

        jitter = color_jitter if active_channels is None else 0.0
        ops: list = []
        if training_mode == "random":
            ops.extend([
                transforms.RandomRotation(15),
                transforms.RandomCrop(int(round(crop_size * 1.2)), pad_if_needed=True),
                transforms.Lambda(lambda x: simulate_fat_droplets(x, self.max_cut_area, self.rng)),
                transforms.CenterCrop(crop_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
            ])
            if jitter > 0:
                ops.append(transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter))
        elif training_mode == "crop":
            ops.extend([
                transforms.RandomRotation(10),
                transforms.Lambda(lambda x: simulate_fat_droplets(x, self.max_cut_area * 0.5, self.rng)),
                transforms.RandomCrop(crop_size, pad_if_needed=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
            ])
            if jitter > 0:
                ops.append(transforms.ColorJitter(brightness=jitter))
        else:
            ops.append(transforms.CenterCrop(crop_size))

        ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return self.num_base * self.repeat

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_idx = index % self.num_base
        patch_tensor = self.transform(self.patches[base_idx])
        if self.training_mode != "val":
            patch_tensor = patch_tensor + 0.01 * torch.randn_like(patch_tensor)
        return patch_tensor, self.external[base_idx], self.labels[base_idx]
