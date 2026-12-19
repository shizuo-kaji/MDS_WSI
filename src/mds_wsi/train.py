"""Training, multi-trial 3-fold stratified CV, and hierarchical WSI patient voting."""

from __future__ import annotations

from dataclasses import asdict
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import WSIExperimentConfig
from .data import (
    TARGET_LABELS,
    WSIPatchDataset,
    list_image_files,
    load_patient_table,
    split_patients_stratified,
)
from .model import MDSClassifier


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    lr_min: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = min(max(0, warmup_epochs), max(0, epochs - 1))
    if warmup > 0:
        s_warm = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup,
        )
        s_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - warmup),
            eta_min=lr_min,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[s_warm, s_cos],
            milestones=[warmup],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=lr_min,
    )


@torch.no_grad()
def evaluate_patch_loader(
    model: MDSClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, list[np.ndarray]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    head_probs: list[list[np.ndarray]] = [[] for _ in TARGET_LABELS]

    for x_img, x_ext, targets in loader:
        x_img = x_img.to(device, non_blocking=True)
        x_ext = x_ext.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(x_img, x_ext)
        loss = sum(criterion(outputs[col], targets[:, col]) for col in range(len(TARGET_LABELS)))
        bs = x_img.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

        for col in range(len(TARGET_LABELS)):
            probs = torch.softmax(outputs[col], dim=1)[:, 1].detach().cpu().numpy()
            head_probs[col].append(probs)

    concatenated = [np.concatenate(chunks, axis=0) if chunks else np.empty(0) for chunks in head_probs]
    return total_loss / max(1, total_n), concatenated


def aggregate_patient_predictions(
    patch_df: pd.DataFrame,
    trial_id: int = 0,
    method: str = "image_mean_patient_median",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Aggregate sliding-window sub-image probabilities into patient-level cMDS & anemia predictions.

    - `image_mean_patient_median` (Paper Section 2.2): average sub-image scores within each
      cropped field image, then take the median across the 5 field images of each patient.
    - `crop_mean`: average all sub-image scores across all field images of each patient directly.
    """
    rows: list[dict[str, Any]] = []
    correct = {lbl: 0 for lbl in TARGET_LABELS}
    patients = sorted(patch_df["patient"].unique())

    for pid in patients:
        p_sub = patch_df[patch_df["patient"] == pid]
        rec: dict[str, Any] = {
            "patient": pid,
            f"CV_{trial_id}": int(p_sub["CV"].iloc[0]),
        }
        for lbl in TARGET_LABELS:
            truth = int(p_sub[lbl].iloc[0])
            if method == "image_mean_patient_median":
                per_image_means = p_sub.groupby("filename")[f"score_{lbl}"].mean()
                score = float(per_image_means.median())
            elif method == "crop_mean":
                score = float(p_sub[f"score_{lbl}"].mean())
            else:
                raise ValueError(f"Unknown aggregation method {method!r}.")

            pred = bool(score > 0.5)
            rec[lbl] = truth
            rec[f"pred_{lbl}_{trial_id}"] = pred
            rec[f"score_{lbl}_{trial_id}"] = score
            correct[lbl] += int(pred == bool(truth))
        rows.append(rec)

    n_patients = max(1, len(patients))
    acc = {lbl: correct[lbl] / n_patients for lbl in TARGET_LABELS}
    summary_df = pd.DataFrame(rows).set_index("patient")
    return summary_df, acc


def fit_single_trial(
    train_folds: list[list[tuple[Path, int, int]]],
    test_folds: list[list[tuple[Path, int, int]]],
    config: WSIExperimentConfig,
    seed: int = 0,
    save_checkpoint_prefix: Path | None = None,
) -> tuple[pd.DataFrame, dict[int, list[dict[str, float]]]]:
    """Run one k-fold cross-validation trial and return out-of-fold patch predictions."""
    seed_everything(seed)
    device = resolve_device(config.device)
    criterion = nn.CrossEntropyLoss().to(device)
    resize = (config.resize_width, config.resize_height)

    patch_results: list[pd.DataFrame] = []
    history: dict[int, list[dict[str, float]]] = {}

    for fold_idx, (tr_records, te_records) in enumerate(zip(train_folds, test_folds, strict=True)):
        model = MDSClassifier(
            model_name=config.model_name,
            update_mode=config.update_mode,
            hidden_dim=config.hidden_dim,
            num_heads=len(TARGET_LABELS),
            pretrained=config.pretrained,
            num_external=config.num_external,
            dropout=config.dropout,
        ).to(device)

        optimizer = torch.optim.SGD(model.trainable_parameters, lr=config.lr, momentum=config.momentum)
        scheduler = _build_scheduler(
            optimizer,
            epochs=config.epochs,
            warmup_epochs=config.warmup_epochs,
            lr_min=config.lr_min,
        )

        train_ds = WSIPatchDataset(
            tr_records,
            active_channels=config.active_channels,
            use_anemia=config.use_anemia,
            training_mode=config.training_mode,
            resize=resize,
            crop_size=config.crop_size,
            overlap=config.overlap,
            repeat=config.repeat,
            max_cut_area=config.max_cut_area,
            color_jitter=config.color_jitter,
            seed=seed + fold_idx,
        )
        test_ds = WSIPatchDataset(
            te_records,
            active_channels=config.active_channels,
            use_anemia=config.use_anemia,
            training_mode="val",
            resize=resize,
            crop_size=config.crop_size,
            overlap=config.overlap,
            seed=seed + fold_idx,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=(len(train_ds) > config.batch_size and len(train_ds) % config.batch_size == 1),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        fold_hist: list[dict[str, float]] = []
        last_probs: list[np.ndarray] = []

        for epoch in range(1, config.epochs + 1):
            model.train()
            running_loss = 0.0
            seen = 0
            for x_img, x_ext, targets in train_loader:
                if x_img.size(0) < 2:
                    # BatchNorm1d requires batch size >= 2 in train mode
                    continue
                x_img = x_img.to(device, non_blocking=True)
                x_ext = x_ext.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad()
                outputs = model(x_img, x_ext)
                loss = sum(criterion(outputs[col], targets[:, col]) for col in range(len(TARGET_LABELS)))
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * x_img.size(0)
                seen += x_img.size(0)

            scheduler.step()
            rec: dict[str, float] = {"epoch": float(epoch), "train_loss": running_loss / max(1, seen)}

            if epoch % config.eval_every == 0 or epoch == config.epochs:
                val_loss, last_probs = evaluate_patch_loader(model, test_loader, criterion, device)
                rec["val_loss"] = val_loss
            fold_hist.append(rec)

        history[fold_idx] = fold_hist
        if save_checkpoint_prefix is not None:
            ckpt_path = Path(f"{save_checkpoint_prefix}_cv{fold_idx}.pt")
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": config.model_name,
                    "update_mode": config.update_mode,
                    "hidden_dim": config.hidden_dim,
                    "num_external": config.num_external,
                    "dropout": config.dropout,
                    "config": asdict(config),
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        fold_df = pd.DataFrame({
            "patient": test_ds.patient_ids,
            "filename": test_ds.filenames,
            "CV": fold_idx,
        })
        for col, lbl in enumerate(TARGET_LABELS):
            fold_df[lbl] = test_ds.labels[:, col].numpy()
            fold_df[f"score_{lbl}"] = last_probs[col]
        patch_results.append(fold_df)

    return pd.concat(patch_results, ignore_index=True), history


def run_multi_trial_cv(
    patient_csv: str | Path,
    image_root: str | Path,
    output_dir: str | Path,
    config: WSIExperimentConfig,
    save_first_trial_models: bool = True,
) -> dict[str, Any]:
    """Execute `config.n_trials` trials of `config.n_splits`-fold stratified CV (Paper Section 2.2)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patient_df = load_patient_table(patient_csv)
    image_paths = list_image_files(image_root)
    if not image_paths:
        raise FileNotFoundError(f"No .jpg/.png files found in {image_root}.")

    merged_trials: pd.DataFrame | None = None
    trial_accs: list[dict[str, Any]] = []

    for t_offset in range(config.n_trials):
        trial_seed = config.start_seed + t_offset
        train_folds, test_folds = split_patients_stratified(
            patient_df,
            image_paths,
            n_splits=config.n_splits,
            seed=trial_seed,
        )
        ckpt_prefix = (out_dir / "checkpoints" / "trial0") if (save_first_trial_models and t_offset == 0) else None
        patch_df, _ = fit_single_trial(
            train_folds=train_folds,
            test_folds=test_folds,
            config=config,
            seed=trial_seed,
            save_checkpoint_prefix=ckpt_prefix,
        )
        patient_pred_df, acc = aggregate_patient_predictions(
            patch_df,
            trial_id=t_offset,
            method=config.aggregation,
        )
        if merged_trials is None:
            merged_trials = patient_pred_df
        else:
            drop_cols = [c for c in TARGET_LABELS if c in patient_pred_df.columns]
            merged_trials = merged_trials.join(patient_pred_df.drop(columns=drop_cols), how="outer")

        trial_accs.append({
            "trial": t_offset,
            "seed": trial_seed,
            "model": config.resolved_name,
            "accuracy_cMDS": acc["MDS"],
            "accuracy_anemia": acc["anemia"],
        })

    assert merged_trials is not None
    trials_csv = out_dir / "trial_predictions.csv"
    merged_trials.to_csv(trials_csv, encoding="utf-8")

    acc_df = pd.DataFrame(trial_accs)
    acc_csv = out_dir / "trial_accuracies.csv"
    acc_df.to_csv(acc_csv, index=False, encoding="utf-8")

    # Multi-trial median score per patient (Paper Fig. 2b / Table 3)
    summary_rows: list[dict[str, Any]] = []
    for pid, row in merged_trials.iterrows():
        mds_scores = [float(row[f"score_MDS_{k}"]) for k in range(config.n_trials)]
        anemia_scores = [float(row[f"score_anemia_{k}"]) for k in range(config.n_trials)]
        mds_med = float(np.median(mds_scores))
        anemia_med = float(np.median(anemia_scores))
        mds_true = int(row["MDS"])
        anemia_true = int(row["anemia"])
        summary_rows.append({
            "patient": pid,
            "MDS": mds_true,
            "anemia": anemia_true,
            "MDS_median": mds_med,
            "anemia_median": anemia_med,
            "MDS_pred": int(mds_med > 0.5),
            "anemia_pred": int(anemia_med > 0.5),
            "MDS_correct": bool((mds_med > 0.5) == (mds_true > 0.5)),
            "anemia_correct": bool((anemia_med > 0.5) == (anemia_true > 0.5)),
        })

    patient_summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "patient_summary.csv"
    patient_summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    meta = {
        "model": config.resolved_name,
        "mean_accuracy_cMDS": float(acc_df["accuracy_cMDS"].mean()),
        "std_accuracy_cMDS": float(acc_df["accuracy_cMDS"].std(ddof=1)) if len(acc_df) > 1 else 0.0,
        "median_trial_patient_accuracy_cMDS": float(patient_summary_df["MDS_correct"].mean()),
        "config": asdict(config),
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "output_dir": str(out_dir),
        "trial_predictions_csv": str(trials_csv),
        "trial_accuracies_csv": str(acc_csv),
        "patient_summary_csv": str(summary_csv),
        "metrics": meta,
    }
