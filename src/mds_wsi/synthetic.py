"""Synthetic bone marrow WSI field & 3-channel mask generator (zero patient data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


def _synthesize_field_and_mask(
    rng: np.random.Generator,
    is_cmds: bool,
    is_anemic: bool,
    width: int = 960,
    height: int = 544,
) -> tuple[Image.Image, Image.Image]:
    """Generate a synthetic bone marrow field RGB image and its 3-channel `[NC, Nucleus, RBC]` mask."""
    rgb = Image.new("RGB", (width, height), color=(234, 229, 235))
    nc_layer = Image.new("L", (width, height), color=0)
    nuc_layer = Image.new("L", (width, height), color=0)
    rbc_layer = Image.new("L", (width, height), color=0)

    d_rgb = ImageDraw.Draw(rgb)
    d_nc = ImageDraw.Draw(nc_layer)
    d_nuc = ImageDraw.Draw(nuc_layer)
    d_rbc = ImageDraw.Draw(rbc_layer)

    # 1. Red blood cells (fewer in anemia; subtle rouleaux/elongation in synthetic cMDS)
    n_rbc = int(rng.integers(110, 145)) if is_anemic else int(rng.integers(210, 260))
    for _ in range(n_rbc):
        cx = int(rng.integers(15, width - 15))
        cy = int(rng.integers(15, height - 15))
        rx = int(rng.integers(9, 14))
        ry = int(rng.integers(7, 11)) if is_cmds else rx

        # In synthetic cMDS, create occasional overlapping rouleaux chains
        chain_len = int(rng.integers(2, 4)) if (is_cmds and rng.random() < 0.35) else 1
        dx = int(rng.integers(-7, 8))
        dy = int(rng.integers(-7, 8))
        for step in range(chain_len):
            x0 = cx + step * dx
            y0 = cy + step * dy
            bbox = (x0 - rx, y0 - ry, x0 + rx, y0 + ry)
            d_rgb.ellipse(bbox, fill=(216, 152, 162), outline=(198, 128, 142))
            d_rbc.ellipse(bbox, fill=255)

    # 2. Nucleated hematopoietic cells (R channel = cytoplasm+nucleus, G channel = nucleus)
    n_nc = int(rng.integers(18, 30))
    for _ in range(n_nc):
        cx = int(rng.integers(24, width - 24))
        cy = int(rng.integers(24, height - 24))
        rc = int(rng.integers(15, 23))
        rn = int(rc * rng.uniform(0.55, 0.75))

        cyto_box = (cx - rc, cy - rc, cx + rc, cy + rc)
        nuc_box = (cx - rn, cy - rn, cx + rn, cy + rn)
        d_rgb.ellipse(cyto_box, fill=(195, 175, 215))
        d_rgb.ellipse(nuc_box, fill=(84, 42, 128))

        d_nc.ellipse(cyto_box, fill=255)
        d_nuc.ellipse(nuc_box, fill=255)
        # Ensure RBC mask does not overlap nucleated cells
        d_rbc.ellipse(cyto_box, fill=0)

    # 3. Occasional bone marrow fat droplet
    for _ in range(int(rng.integers(1, 4))):
        fx = int(rng.integers(30, width - 90))
        fy = int(rng.integers(30, height - 90))
        fr = int(rng.integers(24, 48))
        fbox = (fx, fy, fx + fr, fy + fr)
        d_rgb.ellipse(fbox, fill=(244, 242, 245))
        d_nc.ellipse(fbox, fill=0)
        d_nuc.ellipse(fbox, fill=0)
        d_rbc.ellipse(fbox, fill=0)

    mask_rgb = Image.merge("RGB", (nc_layer, nuc_layer, rbc_layer))
    return rgb, mask_rgb


def generate_synthetic_wsi_cohort(
    output_dir: str | Path,
    num_patients: int = 12,
    views_per_patient: int = 5,
    width: int = 960,
    height: int = 544,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate a synthetic WSI cohort (`patients.csv`, `WSIx40/*.jpg`, `WSIx40_mask/*.png`).

    All patient IDs, ages, labels, field images, and segmentation masks are 100% synthetic.
    """
    if num_patients < 6:
        raise ValueError("num_patients must be at least 6 so 3-fold stratified CV has >=1 positive/negative per fold.")

    root = Path(output_dir)
    rgb_dir = root / "WSIx40"
    mask_dir = root / "WSIx40_mask"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    patients: list[dict[str, str | int]] = []

    for idx in range(num_patients):
        pid = f"S{1001 + idx}"
        is_cmds = bool(idx % 2 == 1)
        class_idx = idx // 2
        # Higher anemia prevalence in cMDS (~75%) vs Normal (~25%), mirroring Table 2 of the paper
        is_anemic = bool((class_idx % 4 != 1) if is_cmds else (class_idx % 4 == 1))
        age = int(rng.integers(58, 88))

        patients.append({
            "ID": pid,
            "age": age,
            "MDS": int(is_cmds),
            "anemia": int(is_anemic),
        })

        for view in range(1, views_per_patient + 1):
            stem = f"{pid}_40_{view}"
            rgb_im, mask_im = _synthesize_field_and_mask(
                rng,
                is_cmds=is_cmds,
                is_anemic=is_anemic,
                width=width,
                height=height,
            )
            rgb_im.save(rgb_dir / f"{stem}.jpg", quality=92)
            mask_im.save(mask_dir / f"{stem}.png")

    csv_path = root / "patients.csv"
    pd.DataFrame(patients).to_csv(csv_path, index=False, encoding="utf-8")
    return {
        "root": root,
        "patients_csv": csv_path,
        "rgb_dir": rgb_dir,
        "mask_dir": mask_dir,
    }
