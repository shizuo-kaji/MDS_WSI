"""Automated unit and integration tests for `mds_wsi`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mds_wsi.cli import main as cli_main
from mds_wsi.config import WSIExperimentConfig
from mds_wsi.data import list_image_files, load_patient_table, split_patients_stratified
from mds_wsi.model import MDSClassifier
from mds_wsi.morphology import analyze_rbc_morphology_cohort
from mds_wsi.segmentation import BCEDiceLoss, SimpleUNet
from mds_wsi.stats import (
    compare_accuracy_distributions,
    delong_roc_test,
    evaluate_morphologist_scores,
    prepare_blinded_human_eval_set,
    stratified_performance_table,
)
from mds_wsi.synthetic import generate_synthetic_wsi_cohort


def test_presets_and_config() -> None:
    cfg = WSIExperimentConfig(preset="AI_RBC+anemia")
    assert cfg.input_type == "RBC"
    assert cfg.use_anemia is True
    assert cfg.active_channels == [2]
    assert cfg.num_external == 1
    assert cfg.resolved_name == "AI_RBC+anemia"

    cfg_nc = WSIExperimentConfig(preset="AI_NC")
    assert cfg_nc.active_channels == [0, 1]
    assert cfg_nc.num_external == 0


def test_classifier_bn_freezing_and_forward() -> None:
    model = MDSClassifier(
        model_name="resnet18",
        update_mode="BN",
        hidden_dim=64,
        pretrained=False,
        num_external=1,
    )
    # Conv weights in backbone must be frozen, while BN weights and heads are trainable
    assert model.backbone.conv1.weight.requires_grad is False
    assert model.backbone.bn1.weight.requires_grad is True
    assert all(p.requires_grad for p in model.heads.parameters())

    x = torch.randn(4, 3, 224, 224)
    ext = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    outs = model(x, ext)
    assert len(outs) == 2
    assert outs[0].shape == (4, 2)
    assert outs[1].shape == (4, 2)


def test_unet_and_bce_dice_loss() -> None:
    unet = SimpleUNet(pretrained=False, out_channels=3)
    x = torch.randn(2, 3, 128, 128)
    y = (torch.rand(2, 3, 128, 128) > 0.5).float()
    logits = unet(x)
    assert logits.shape == (2, 3, 128, 128)
    loss = BCEDiceLoss()(logits, y)
    assert float(loss.item()) > 0.0


def test_delong_and_stats() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    s_good = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.7, 0.85, 0.9, 0.6, 0.95])
    s_weak = np.array([0.4, 0.5, 0.2, 0.6, 0.3, 0.45, 0.7, 0.55, 0.5, 0.8])

    res = delong_roc_test(y, s_good, s_weak)
    assert np.isclose(res["auc_a"], 1.0)
    assert res["auc_a"] > res["auc_b"]
    assert 0.0 <= res["p_value"] <= 1.0

    identical = delong_roc_test(y, s_good, s_good)
    assert identical["auc_diff"] == 0.0
    assert identical["p_value"] == 1.0

    comp = compare_accuracy_distributions([0.70, 0.72, 0.74, 0.75], [0.81, 0.83, 0.84, 0.86], paired=False)
    assert comp["mean_b"] > comp["mean_a"]

    mdf = pd.DataFrame({"MDS": [0, 0, 1, 1], "doc1": [0.25, 0.5, 0.75, 1.0]})
    meval = evaluate_morphologist_scores(mdf, ["doc1"], truth_col="MDS")
    assert int(meval.loc[0, "excluded_ties"]) == 1
    assert np.isclose(float(meval.loc[0, "accuracy_cMDS"]), 1.0)


def test_end_to_end_wsi_cli(tmp_path: Path) -> None:
    cohort_dir = tmp_path / "dummy_wsi"
    paths = generate_synthetic_wsi_cohort(
        cohort_dir,
        num_patients=6,
        views_per_patient=2,
        width=480,
        height=288,
        seed=123,
    )

    patient_df = load_patient_table(paths["patients_csv"])
    img_files = list_image_files(paths["mask_dir"])
    tr_folds, te_folds = split_patients_stratified(patient_df, img_files, n_splits=3, seed=1)
    # Verify strict patient-level disjointness between train and test folds
    for tr, te in zip(tr_folds, te_folds, strict=True):
        tr_pids = {p.stem.split("_")[0] for p, _, _ in tr}
        te_pids = {p.stem.split("_")[0] for p, _, _ in te}
        assert tr_pids.isdisjoint(te_pids)

    out_run = tmp_path / "run_rbc"
    rc = cli_main([
        "train",
        "--patients-csv", str(paths["patients_csv"]),
        "--image-root", str(paths["mask_dir"]),
        "--preset", "AI_RBC+anemia",
        "--model-name", "resnet18",
        "--no-pretrained",
        "--epochs", "2",
        "--repeat", "1",
        "--batch-size", "4",
        "--n-splits", "3",
        "--n-trials", "2",
        "--device", "cpu",
        "--output-dir", str(out_run),
    ])
    assert rc == 0
    assert (out_run / "patient_summary.csv").is_file()
    assert (out_run / "trial_accuracies.csv").is_file()

    tbl3 = stratified_performance_table(pd.read_csv(out_run / "patient_summary.csv"))
    assert len(tbl3) == 3

    morph = analyze_rbc_morphology_cohort(
        paths["patients_csv"],
        paths["mask_dir"],
        tmp_path / "rbc_morph",
    )
    assert Path(morph["csv_path"]).is_file()

    cam_file = tmp_path / "cam.png"
    rc_cam = cli_main([
        "gradcam",
        "--checkpoint", str(out_run / "checkpoints" / "trial0_cv0.pt"),
        "--image", str(img_files[0]),
        "--input-type", "RBC",
        "--anemia", "1",
        "--device", "cpu",
        "--output", str(cam_file),
    ])
    assert rc_cam == 0
    assert cam_file.is_file()

    key_csv = prepare_blinded_human_eval_set(paths["rgb_dir"], tmp_path / "blinded", n_evaluators=2)
    assert key_csv.is_file()
    assert cli_main([
        "segment-predict",
        "--image-dir", str(paths["rgb_dir"]),
        "--output-dir", str(tmp_path / "hsv_masks"),
    ]) == 0


def test_synthetic_cohort_anemia_prevalence(tmp_path: Path) -> None:
    paths = generate_synthetic_wsi_cohort(
        tmp_path / "prev16",
        num_patients=16,
        views_per_patient=1,
        width=160,
        height=160,
        seed=0,
    )
    df = pd.read_csv(paths["patients_csv"])
    cmds = df[df["MDS"] == 1]
    normal = df[df["MDS"] == 0]
    assert len(cmds) == 8
    assert len(normal) == 8
    assert np.isclose(cmds["anemia"].mean(), 0.75)
    assert np.isclose(normal["anemia"].mean(), 0.25)

    paths_min = generate_synthetic_wsi_cohort(
        tmp_path / "prev6",
        num_patients=6,
        views_per_patient=1,
        width=160,
        height=160,
        seed=0,
    )
    df_min = pd.read_csv(paths_min["patients_csv"])
    assert set(df_min[df_min["MDS"] == 1]["anemia"]) == {0, 1}
    assert set(df_min[df_min["MDS"] == 0]["anemia"]) == {0, 1}

    paths_odd = generate_synthetic_wsi_cohort(
        tmp_path / "prev11",
        num_patients=11,
        views_per_patient=1,
        width=160,
        height=160,
        seed=0,
    )
    df_odd = pd.read_csv(paths_odd["patients_csv"])
    assert set(df_odd[df_odd["MDS"] == 1]["anemia"]) == {0, 1}
    assert set(df_odd[df_odd["MDS"] == 0]["anemia"]) == {0, 1}
