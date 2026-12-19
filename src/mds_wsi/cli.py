"""Command-line interface for WSI-based cMDS morphological assessment (`mds-wsi`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import MODEL_PRESETS, WSIExperimentConfig
from .morphology import analyze_rbc_morphology_cohort, save_wsi_gradcam_pp
from .segmentation import predict_masks_directory, train_unet_segmentation
from .stats import (
    compare_accuracy_distributions,
    delong_roc_test,
    plot_accuracy_boxplot,
    plot_roc_curves,
    prepare_blinded_human_eval_set,
    stratified_performance_table,
)
from .synthetic import generate_synthetic_wsi_cohort
from .train import run_multi_trial_cv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mds-wsi",
        description=(
            "WSI-based morphological assessment of cytogenetically defined MDS "
            "(Kaji, Kawai, Shimbo, Maeda, Matsuda, & Mori, Leukemia Research 2025)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. generate-dummy
    p_dum = sub.add_parser("generate-dummy", help="Generate synthetic WSI fields, 3-channel masks, and patients.csv")
    p_dum.add_argument("--output-dir", "-o", default="dummy_wsi", help="Output directory")
    p_dum.add_argument("--num-patients", "-n", type=int, default=12, help="Number of synthetic patients (>=6)")
    p_dum.add_argument("--views-per-patient", type=int, default=5, help="Cropped field views per patient (paper: 5)")
    p_dum.add_argument("--seed", type=int, default=42, help="Random seed")

    # 2. segment-train
    p_st = sub.add_parser("segment-train", help="Train U-Net (EfficientNet-B0) 3-channel cell/RBC segmentation model")
    p_st.add_argument("--image-dir", required=True, help="Directory of RGB WSI field images")
    p_st.add_argument("--mask-dir", required=True, help="Directory of 3-channel [NC, Nucleus, RBC] PNG masks")
    p_st.add_argument("--output", "-o", required=True, help="Output .pt checkpoint path")
    p_st.add_argument("--epochs", type=int, default=100, help="Training epochs (paper: 100)")
    p_st.add_argument("--batch-size", type=int, default=8, help="Mini-batch size")
    p_st.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    p_st.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p_st.add_argument("--device", default="auto")

    # 3. segment-predict
    p_sp = sub.add_parser("segment-predict", help="Generate 3-channel [NC, Nucleus, RBC] masks from RGB field images")
    p_sp.add_argument("--image-dir", required=True, help="Input RGB WSI field directory")
    p_sp.add_argument("--output-dir", "-o", required=True, help="Output PNG mask directory")
    p_sp.add_argument("--checkpoint", default=None, help="Trained U-Net checkpoint (omit for HSV baseline)")
    p_sp.add_argument("--device", default="auto")

    # 4. train
    p_tr = sub.add_parser("train", help="Run multi-trial stratified CV for cMDS classification")
    p_tr.add_argument("--patients-csv", required=True, help="CSV with columns: ID, age, MDS, anemia")
    p_tr.add_argument("--image-root", required=True, help="Directory of RGB images (for RGB) or mask PNGs (for RBC/NC)")
    p_tr.add_argument("--output-dir", "-o", default="outputs/wsi_run", help="Output directory")
    p_tr.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default=None, help="Table 1 model preset")
    p_tr.add_argument("--input-type", choices=["RBC", "NC", "RGB"], default="RBC", help="Image modality")
    p_tr.add_argument("--use-anemia", action=argparse.BooleanOptionalAction, default=True, help="Append anemia label")
    p_tr.add_argument("--model-name", default="efficientnet_b0", help="Backbone (efficientnet_b0, swin_small_patch4_window7_224, ...)")
    p_tr.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p_tr.add_argument("--update-mode", choices=["BN", "head", "all"], default="BN", help="Fine-tuning layer scope")
    p_tr.add_argument("--epochs", "-e", type=int, default=20, help="Outer epochs per fold (paper: 20 x repeat 30 = 600 sweeps)")
    p_tr.add_argument("--repeat", type=int, default=30, help="Dataset repeat multiplier per epoch (paper: 30)")
    p_tr.add_argument("--batch-size", "-b", type=int, default=32, help="Mini-batch size")
    p_tr.add_argument("--lr", type=float, default=1e-2, help="SGD peak learning rate")
    p_tr.add_argument("--momentum", type=float, default=0.0, help="SGD momentum (default: 0.0)")
    p_tr.add_argument("--n-splits", type=int, default=3, help="Stratified CV folds (paper: 3)")
    p_tr.add_argument("--n-trials", type=int, default=20, help="Repeated CV trials with distinct seeds (paper: 20)")
    p_tr.add_argument("--start-seed", type=int, default=0, help="Starting random seed")
    p_tr.add_argument("--aggregation", choices=["image_mean_patient_median", "crop_mean"], default="image_mean_patient_median")
    p_tr.add_argument("--device", default="auto")

    # 5. stats
    p_an = sub.add_parser("stats", help="Compute Table 3 stratified metrics, ROC curves, DeLong test, or accuracy tests")
    p_an.add_argument("--patient-summary", default=None, help="patient_summary.csv from `mds-wsi train` for Table 3 & ROC")
    p_an.add_argument("--compare-summary", default=None, help="Second patient_summary.csv for paired DeLong ROC comparison")
    p_an.add_argument("--acc-csvs", nargs="*", default=None, help="Two or more trial_accuracies.csv files to compare")
    p_an.add_argument("--acc-labels", nargs="*", default=None, help="Labels corresponding to --acc-csvs")
    p_an.add_argument("--paired", action="store_true", help="Use paired Wilcoxon signed-rank test instead of Mann-Whitney U")
    p_an.add_argument("--output-dir", "-o", default="outputs/stats", help="Directory for plots and JSON/CSV summaries")

    # 6. rbc-morphology
    p_rbc = sub.add_parser("rbc-morphology", help="Analyze RBC connected-component sizes (Supplementary Fig. S3)")
    p_rbc.add_argument("--patients-csv", required=True, help="Patient CSV (ID, age, MDS, anemia)")
    p_rbc.add_argument("--mask-dir", required=True, help="Directory of 3-channel mask PNGs")
    p_rbc.add_argument("--output-dir", "-o", default="outputs/rbc_morphology")

    # 7. gradcam
    p_gc = sub.add_parser("gradcam", help="Generate Grad-CAM++ attribution map (Supplementary Fig. S4)")
    p_gc.add_argument("--checkpoint", "-m", required=True, help="Saved fold .pt checkpoint")
    p_gc.add_argument("--image", "-i", required=True, help="Input WSI field image or mask PNG")
    p_gc.add_argument("--output", "-o", required=True, help="Output PNG/JPG overlay path")
    p_gc.add_argument("--input-type", choices=["RBC", "NC", "RGB"], default="RBC")
    p_gc.add_argument("--anemia", type=int, choices=[0, 1], default=0, help="Patient anemia label (0 or 1)")
    p_gc.add_argument("--device", default="auto")

    # 8. prepare-human-eval
    p_hm = sub.add_parser("prepare-human-eval", help="Create blinded randomized image sets for morphologists")
    p_hm.add_argument("--image-dir", required=True, help="Source RGB field image directory")
    p_hm.add_argument("--output-dir", "-o", required=True, help="Output directory for blinded evaluator folders")
    p_hm.add_argument("--n-evaluators", type=int, default=3, help="Number of human evaluators (default: 3)")
    p_hm.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-dummy":
        paths = generate_synthetic_wsi_cohort(
            output_dir=args.output_dir,
            num_patients=args.num_patients,
            views_per_patient=args.views_per_patient,
            seed=args.seed,
        )
        print(f"Generated synthetic WSI cohort at: {paths['root']}")
        return 0

    if args.command == "segment-train":
        ckpt = train_unet_segmentation(
            image_dir=args.image_dir,
            mask_dir=args.mask_dir,
            output_checkpoint=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            pretrained=args.pretrained,
            device=args.device,
        )
        print(f"Saved U-Net checkpoint to {ckpt}")
        return 0

    if args.command == "segment-predict":
        written = predict_masks_directory(
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            checkpoint=args.checkpoint,
            device=args.device,
        )
        print(f"Wrote {len(written)} segmentation mask PNGs to {args.output_dir}")
        return 0

    if args.command == "train":
        cfg = WSIExperimentConfig(
            preset=args.preset,
            input_type=args.input_type,
            use_anemia=args.use_anemia,
            model_name=args.model_name,
            pretrained=args.pretrained,
            update_mode=args.update_mode,
            epochs=args.epochs,
            repeat=args.repeat,
            batch_size=args.batch_size,
            lr=args.lr,
            momentum=args.momentum,
            n_splits=args.n_splits,
            n_trials=args.n_trials,
            start_seed=args.start_seed,
            aggregation=args.aggregation,
            device=args.device,
        )
        res = run_multi_trial_cv(
            patient_csv=args.patients_csv,
            image_root=args.image_root,
            output_dir=args.output_dir,
            config=cfg,
        )
        print(json.dumps(res["metrics"], indent=2))
        return 0

    if args.command == "stats":
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report: dict = {}

        if args.patient_summary:
            s1 = pd.read_csv(args.patient_summary)
            tbl3 = stratified_performance_table(s1)
            tbl3.to_csv(out_dir / "table3_stratified_metrics.csv", index=False, encoding="utf-8")
            report["table3"] = tbl3.to_dict(orient="records")
            plot_roc_curves(s1, score_cols=["MDS_median"], truth_col="MDS", output_path=out_dir / "roc.png")

            if args.compare_summary:
                s2 = pd.read_csv(args.compare_summary)
                merged = s1.merge(s2, on="patient", suffixes=("_a", "_b"))
                report["delong_test"] = delong_roc_test(
                    merged["MDS_a"].to_numpy(),
                    merged["MDS_median_a"].to_numpy(),
                    merged["MDS_median_b"].to_numpy(),
                )

        if args.acc_csvs and len(args.acc_csvs) >= 2:
            labels = args.acc_labels if (args.acc_labels and len(args.acc_labels) == len(args.acc_csvs)) else [
                Path(p).parent.name or f"model_{i}" for i, p in enumerate(args.acc_csvs)
            ]
            frames = {lbl: pd.read_csv(p) for lbl, p in zip(labels, args.acc_csvs, strict=True)}
            plot_accuracy_boxplot(frames, out_dir / "accuracy_comparison.png")
            report["pairwise_accuracy_test"] = compare_accuracy_distributions(
                frames[labels[0]]["accuracy_cMDS"],
                frames[labels[1]]["accuracy_cMDS"],
                paired=args.paired,
            )

        (out_dir / "stats_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "rbc-morphology":
        res = analyze_rbc_morphology_cohort(
            patient_csv=args.patients_csv,
            mask_dir=args.mask_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "gradcam":
        channels = None if args.input_type == "RGB" else ([2] if args.input_type == "RBC" else [0, 1])
        out = save_wsi_gradcam_pp(
            checkpoint_path=args.checkpoint,
            image_path=args.image,
            output_path=args.output,
            anemia_flag=args.anemia,
            active_channels=channels,
            device=args.device,
        )
        print(f"Saved Grad-CAM++ visualization to {out}")
        return 0

    if args.command == "prepare-human-eval":
        key = prepare_blinded_human_eval_set(
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            n_evaluators=args.n_evaluators,
            seed=args.seed,
        )
        print(f"Created blinded evaluation set and key at {key}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
