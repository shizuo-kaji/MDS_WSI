# MDS_WSI: Morphological Assessment of MDS on Whole Slide Images

> **Interactive Web Demo:** https://shizuo-kaji.github.io/MDS_WSI/  
> Zero-build ES2022 companion page featuring the disentangled 3-channel mask pipeline, 5-field hierarchical patient voting, and an in-browser synthetic morphological-feature logistic regression demo (Newton-Raphson IRLS, ROC/DeLong test, and anemia-stratified metrics; bilingual EN / 日本語). All web demo data are 100% synthetic — no clinical WSI images or patient records are included.

PyTorch companion code for:

> **Deep learning-based morphological assessment of myelodysplastic syndrome on bone marrow smears**  
> Shizuo Kaji, Hiroki Kawai, Kei Shimbo, Tomoya Maeda, Akira Matsuda & Jinichi Mori  
> *Leukemia Research* **157**, 107923 (2025) — https://doi.org/10.1016/j.leukres.2025.107923

*(For our earlier single-cell dysplasia grading study, see [`shizuo-kaji/MyelodysplasticSyndrome`](https://github.com/shizuo-kaji/MyelodysplasticSyndrome) and its [Web Demo](https://shizuo-kaji.github.io/MyelodysplasticSyndrome/).)*

---

## Method Overview

![MDS_WSI Pipeline Scheme](docs/assets/scheme.svg)

*(The original pipeline figure is also preserved at [`assets/scheme.svg`](assets/scheme.svg).)*

To uncover objective morphological features of **cytogenetically defined MDS (cMDS)** without relying on subjective dysplasia annotations, this pipeline disentangles cellular color/texture from contour and spatial distribution using segmented binary masks:

- **3-Channel Segmentation**: A U-Net (`EfficientNet-B0` encoder, BCE + Dice loss) segments 40× cropped WSI fields into 3-channel mask PNGs — **Red**: nucleated cells, **Green**: nuclei, **Blue**: red blood cells (RBCs).
- **Six Controlled Model Variants (Table 1)**: `EfficientNet-B0` classifiers (updating BatchNorm and FC layers) are trained on **`RGB`** color fields, **`RBC`** masks, or **`NC`** (nucleated cell + nucleus) masks, with or without clinical **anemia** ($\text{Hb} < 10\text{ g/dL}$) concatenated before the FC head:
  `AI_RBC`, `AI_RBC+anemia`, `AI_NC`, `AI_NC+anemia`, `AI_RGB`, `AI_RGB+anemia`.
- **Patient-Level Hierarchical Voting**: Sliding-window patch scores are averaged per field image, and the **median** across 5 cropped fields defines each patient's cMDS score (evaluated over **20 trials** of **3-fold CV** stratified by cMDS and median age).
- **Key Finding**: `AI_RBC+anemia` achieves the highest diagnostic accuracy and AUC, demonstrating that erythrocyte shape and distribution carry diagnostic signal for cMDS independent of anemia.

---

## Installation

```bash
pip install -e .
# Optional extras (timm model zoo, segmentation_models_pytorch):
pip install -e ".[extra]"
```

---

## Quickstart (Synthetic Data)

No clinical WSI images or patient tables are distributed in this repository. Use the synthetic cohort generator to verify training, statistical tests, and visualization immediately:

```bash
# 1. Generate 12 synthetic patients x 5 WSI fields + 3-channel masks + patients.csv
mds-wsi generate-dummy --output-dir dummy_wsi --num-patients 12 --views-per-patient 5

# 2. Train AI_RBC+anemia (use --epochs 20 --repeat 30 --n-trials 20 for full paper settings)
mds-wsi train \
  --patients-csv dummy_wsi/patients.csv \
  --image-root dummy_wsi/WSIx40_mask \
  --preset AI_RBC+anemia \
  --epochs 5 --repeat 2 --n-trials 2 \
  --output-dir outputs/demo

# 3. Run Table 3 anemia-stratified metrics, ROC/DeLong analysis, RBC morphology, and Grad-CAM++
mds-wsi stats --patient-summary outputs/demo/patient_summary.csv --output-dir outputs/demo_stats
mds-wsi rbc-morphology --patients-csv dummy_wsi/patients.csv --mask-dir dummy_wsi/WSIx40_mask -o outputs/demo_rbc
mds-wsi gradcam -m outputs/demo/checkpoints/trial0_cv0.pt -i dummy_wsi/WSIx40_mask/S1002_40_1.png -o outputs/demo/gradcam.png
```

Interactive notebooks are also available: [`MDS_timm.ipynb`](MDS_timm.ipynb) and [`statistical_analysis.ipynb`](statistical_analysis.ipynb) (including pure-Python DeLong correlated ROC tests, Wilcoxon/Mann–Whitney comparisons, and Table 3 metrics).

---

## Using Your Own Data

1. **Input files**:
   - `patients.csv` with columns `ID,age,MDS,anemia` (`MDS` and `anemia` as `0`/`1` or `FALSE`/`TRUE`).
   - `WSIx40/<ID>_40_<1..5>.jpg`: 5 cropped 40× RGB fields per patient.
   - `WSIx40_mask/<ID>_40_<1..5>.png`: 3-channel masks (`R`: nucleated cells, `G`: nuclei, `B`: RBCs). You can also train/run the U-Net segmenter via `mds-wsi segment-train` and `mds-wsi segment-predict`.

2. **Reproducing paper experiments (20 trials × 3-fold CV, 600 effective sweeps)**:
   ```bash
   # Mask models: AI_RBC, AI_RBC+anemia, AI_NC, AI_NC+anemia
   mds-wsi train --patients-csv patients.csv --image-root WSIx40_mask --preset AI_RBC+anemia --output-dir outputs/AI_RBC+anemia

   # Color models: AI_RGB, AI_RGB+anemia (pass --model-name swin_small_patch4_window7_224 for Swin ablation)
   mds-wsi train --patients-csv patients.csv --image-root WSIx40 --preset AI_RGB --output-dir outputs/AI_RGB
   ```

---

## Data Availability

As stated in the paper, the clinical image dataset is available from the corresponding author upon reasonable request.

## Citation

Kaji, S., Kawai, H., Shimbo, K., Maeda, T., Matsuda, A., & Mori, J. Deep learning-based morphological assessment of myelodysplastic syndrome on bone marrow smears. *Leukemia Research* **157**, 107923 (2025). https://doi.org/10.1016/j.leukres.2025.107923

```bibtex
@article{kaji2025deep,
  title   = {Deep learning-based morphological assessment of myelodysplastic syndrome on bone marrow smears},
  author  = {Kaji, Shizuo and Kawai, Hiroki and Shimbo, Kei and Maeda, Tomoya and Matsuda, Akira and Mori, Jinichi},
  journal = {Leukemia Research},
  volume  = {157},
  pages   = {107923},
  year    = {2025},
  doi     = {10.1016/j.leukres.2025.107923}
}
```

## Acknowledgments & License

The organization, modular refactoring, and interactive GitHub Pages companion overview of this repository were assisted by Google Gemini and Claude. Released under the [MIT License](LICENSE).
