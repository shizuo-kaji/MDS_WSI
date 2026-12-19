"""RBC connected-component (rouleaux) analysis and pure-PyTorch Grad-CAM++ visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats as sp_stats
from skimage.measure import label, regionprops_table
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import seaborn as sns

from .data import NORM_MEAN, NORM_STD, extract_patient_id, list_image_files, load_patient_table, select_mask_channels
from .model import MDSClassifier


def rbc_connected_component_stats(
    mask_img: Image.Image | np.ndarray,
    trim_percent: float = 20.0,
    threshold: int = 100,
) -> dict[str, float]:
    """Compute trimmed mean size, area fraction, and count of connected components in the RBC mask.

    Corresponds to Supplementary Fig. S3 (rouleaux / RBC cluster morphology analysis).
    """
    arr = np.asarray(mask_img)
    rbc_binary = arr[:, :, 2] > threshold if arr.ndim == 3 else arr > threshold
    labeled = label(rbc_binary)
    props = pd.DataFrame(regionprops_table(labeled, properties=["area"]))
    if props.empty:
        return {"mean_size": 0.0, "area_ratio": 0.0, "num_components": 0.0}

    areas = props["area"].to_numpy(dtype=np.float64)
    if len(areas) >= 5 and 0.0 < trim_percent < 50.0:
        low, high = np.percentile(areas, [trim_percent, 100.0 - trim_percent])
        trimmed = areas[(areas > low) & (areas < high)]
        if len(trimmed) > 0:
            areas = trimmed

    return {
        "mean_size": float(np.mean(areas)),
        "area_ratio": float(rbc_binary.sum() / rbc_binary.size),
        "num_components": float(len(areas)),
    }


def analyze_rbc_morphology_cohort(
    patient_csv: str | Path,
    mask_dir: str | Path,
    output_dir: str | Path,
    trim_percent: float = 20.0,
) -> dict[str, Any]:
    """Analyze RBC connected-component size across Normal vs cMDS stratified by anemia status."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patient_df = load_patient_table(patient_csv)

    rows: list[dict[str, Any]] = []
    for mask_path in list_image_files(mask_dir):
        pid = extract_patient_id(mask_path)
        if pid not in patient_df.index:
            continue
        with Image.open(mask_path) as im:
            cc = rbc_connected_component_stats(im.convert("RGB"), trim_percent=trim_percent)
        rows.append({
            "filename": mask_path.name,
            "patient": pid,
            "MDS": int(patient_df.loc[pid, "MDS"]),
            "anemia": int(patient_df.loc[pid, "anemia"]),
            **cc,
        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "rbc_connected_components.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    subgroup_tests: dict[str, Any] = {}
    for anemia_val, label_str in [(1, "with_anemia"), (0, "without_anemia")]:
        sub = df[df["anemia"] == anemia_val]
        g_norm = sub[sub["MDS"] == 0]["mean_size"].to_numpy()
        g_mds = sub[sub["MDS"] == 1]["mean_size"].to_numpy()
        if len(g_norm) > 0 and len(g_mds) > 0:
            res = sp_stats.mannwhitneyu(g_norm, g_mds, alternative="two-sided")
            subgroup_tests[label_str] = {
                "n_normal_images": len(g_norm),
                "n_cmds_images": len(g_mds),
                "mean_size_normal": float(np.mean(g_norm)),
                "mean_size_cmds": float(np.mean(g_mds)),
                "mannwhitney_u": float(res.statistic),
                "p_value": float(res.pvalue),
            }

    if not df.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=160)
        plot_df = df.copy()
        plot_df["Anemia"] = plot_df["anemia"].map({0: "Without anemia", 1: "With anemia"})
        plot_df["Group"] = plot_df["MDS"].map({0: "Normal", 1: "cMDS"})
        sns.boxplot(data=plot_df, x="Anemia", y="mean_size", hue="Group", ax=ax)
        ax.set_ylabel("Trimmed Mean RBC Component Area (px)")
        ax.set_xlabel("")
        ax.set_title("RBC Connected-Component Size by Anemia and cMDS Status")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "rbc_component_size.png")
        plt.close(fig)

    return {"csv_path": str(csv_path), "tests": subgroup_tests}


def compute_wsi_gradcam_pp(
    model: MDSClassifier,
    input_tensor: torch.Tensor,
    ext_tensor: torch.Tensor | None = None,
    target_class: int = 1,
) -> np.ndarray:
    """Compute pure-PyTorch Grad-CAM++ heatmap for the cMDS head of `MDSClassifier`."""
    if model.gradcam_layer is None:
        raise ValueError("Backbone does not expose `gradcam_layer` for Grad-CAM++.")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    h_fwd = model.gradcam_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    h_bwd = model.gradcam_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))
    try:
        model.eval()
        model.zero_grad()
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model.forward_mds_logits(x, ext_tensor)
        logits[0, target_class].backward()

        act = activations[0]
        grad = gradients[0]
        # Swin features may be NHWC instead of NCHW; convert to NCHW if needed
        if act.ndim == 4 and act.shape[1] != grad.shape[1]:
            pass
        if act.ndim == 4 and act.shape[-1] > act.shape[1] and act.shape[1] <= 16:
            act = act.permute(0, 3, 1, 2).contiguous()
            grad = grad.permute(0, 3, 1, 2).contiguous()

        grad2 = grad.pow(2)
        grad3 = grad.pow(3)
        denom = 2.0 * grad2 + (act * grad3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
        alpha = grad2 / (denom + 1e-7)
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        heat = cam.squeeze().detach().cpu().numpy()
        lo, hi = float(heat.min()), float(heat.max())
        return (heat - lo) / (hi - lo) if hi > lo else np.zeros_like(heat)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def save_wsi_gradcam_pp(
    checkpoint_path: str | Path,
    image_path: str | Path,
    output_path: str | Path,
    anemia_flag: int = 0,
    active_channels: list[int] | None = None,
    crop_size: int = 224,
    alpha: float = 0.45,
    device: str = "auto",
) -> Path:
    """Load a saved `MDSClassifier` checkpoint and render a Grad-CAM++ overlay (Supplementary Fig. S4)."""
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ckpt = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)

    model = MDSClassifier(
        model_name=ckpt["model_name"],
        update_mode=ckpt.get("update_mode", "BN"),
        hidden_dim=ckpt.get("hidden_dim", 512),
        pretrained=False,
        num_external=ckpt.get("num_external", 0),
        dropout=ckpt.get("dropout", 0.5),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with Image.open(image_path) as raw_im:
        masked = select_mask_channels(raw_im, active_channels)
    resized = masked.resize((crop_size, crop_size), Image.Resampling.LANCZOS)

    x = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)(transforms.ToTensor()(resized)).unsqueeze(0).to(dev)
    ext = (
        torch.tensor([[float(anemia_flag)]], dtype=torch.float32, device=dev)
        if model.num_external > 0
        else None
    )
    heat = compute_wsi_gradcam_pp(model, x, ext_tensor=ext, target_class=1)

    base = np.asarray(resized, dtype=np.float32) / 255.0
    jet = matplotlib.colormaps["jet"](heat)[..., :3].astype(np.float32)
    overlay = np.clip((1.0 - alpha) * base + alpha * jet, 0.0, 1.0)
    panel = np.concatenate([(base * 255).astype(np.uint8), (overlay * 255).astype(np.uint8)], axis=1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(out)
    return out
