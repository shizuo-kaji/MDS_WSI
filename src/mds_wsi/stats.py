"""Statistical analyses, exact DeLong correlated ROC test, Table 3 metrics, and human-eval utilities."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def _delong_structural_components(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute AUC and DeLong structural components V10 (positives) and V01 (negatives)."""
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        raise ValueError("Both positive (1) and negative (0) examples are required for DeLong's test.")

    # Pairwise Mann-Whitney kernel: 1(pos > neg) + 0.5 * 1(pos == neg)
    diff = pos[:, None] - neg[None, :]
    kernel = np.where(diff > 0, 1.0, np.where(diff == 0, 0.5, 0.0))
    v10 = kernel.mean(axis=1)  # shape (n1,)
    v01 = kernel.mean(axis=0)  # shape (n0,)
    auc = float(kernel.mean())
    return auc, v10, v01


def delong_roc_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alternative: str = "two-sided",
) -> dict[str, float]:
    """Exact DeLong's test for two correlated ROC curves (DeLong et al., Biometrics 1988).

    Replaces R's `pROC::roc.test(rocA, rocB, method='delong')` in pure Python/SciPy.
    """
    yt = np.asarray(y_true, dtype=int)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)

    valid = ~(np.isnan(sa) | np.isnan(sb))
    yt, sa, sb = yt[valid], sa[valid], sb[valid]

    auc_a, v10_a, v01_a = _delong_structural_components(yt, sa)
    auc_b, v10_b, v01_b = _delong_structural_components(yt, sb)
    n1, n0 = len(v10_a), len(v01_a)

    v10 = np.vstack([v10_a, v10_b])  # (2, n1)
    v01 = np.vstack([v01_a, v01_b])  # (2, n0)
    s10 = np.cov(v10, ddof=1) if n1 > 1 else np.zeros((2, 2))
    s01 = np.cov(v01, ddof=1) if n0 > 1 else np.zeros((2, 2))
    cov = (s10 / n1) + (s01 / n0)

    diff = auc_a - auc_b
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = float(np.sqrt(max(0.0, var_diff)))

    if se == 0.0:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / se
        if alternative in {"two-sided", "two.sided"}:
            p_val = float(2.0 * sp_stats.norm.sf(abs(z_stat)))
        elif alternative == "greater":
            p_val = float(sp_stats.norm.sf(z_stat))
        elif alternative == "less":
            p_val = float(sp_stats.norm.cdf(z_stat))
        else:
            raise ValueError(f"Unsupported alternative {alternative!r}.")

    ci_low = diff - 1.959963984540054 * se
    ci_high = diff + 1.959963984540054 * se
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": diff,
        "se_diff": se,
        "z_stat": float(z_stat),
        "p_value": p_val,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def compare_accuracy_distributions(
    acc_a: np.ndarray | list[float],
    acc_b: np.ndarray | list[float],
    paired: bool = False,
    bonferroni_n: int = 1,
) -> dict[str, float]:
    """Compare two accuracy distributions via Wilcoxon signed-rank (paired) or Mann-Whitney U test."""
    a = np.asarray(acc_a, dtype=np.float64)
    b = np.asarray(acc_b, dtype=np.float64)
    if paired:
        res = sp_stats.wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        stat_name = "wilcoxon_stat"
    else:
        res = sp_stats.mannwhitneyu(a, b, alternative="two-sided")
        stat_name = "mannwhitney_u"

    p_raw = float(res.pvalue)
    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median_a": float(np.median(a)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "median_b": float(np.median(b)),
        stat_name: float(res.statistic),
        "p_value": p_raw,
        "p_value_bonferroni": min(1.0, p_raw * max(1, int(bonferroni_n))),
    }


def stratified_performance_table(
    summary_df: pd.DataFrame,
    model_label: str = "AI_RBC+anemia",
    truth_col: str = "MDS",
    pred_col: str = "MDS_pred",
    anemia_col: str = "anemia",
) -> pd.DataFrame:
    """Compute Table 3 performance metrics across all patients, w/ anemia, and w/o anemia."""
    subsets = [
        (f"{model_label} (all patients)", summary_df),
        (f"{model_label} (patients w/ anemia)", summary_df[summary_df[anemia_col] == 1]),
        (f"{model_label} (patients w/o anemia)", summary_df[summary_df[anemia_col] == 0]),
    ]
    rows: list[dict[str, Any]] = []
    for label, sub in subsets:
        if len(sub) == 0:
            continue
        yt = sub[truth_col].to_numpy(dtype=int)
        yp = sub[pred_col].to_numpy(dtype=int)
        prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
        cm = confusion_matrix(yt, yp, labels=[0, 1])  # [[TN, FP], [FN, TP]]
        rows.append({
            "model": label,
            "n": len(sub),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "accuracy": float((yt == yp).mean()),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        })
    return pd.DataFrame(rows)


def evaluate_morphologist_scores(
    df: pd.DataFrame,
    score_cols: list[str],
    truth_col: str = "MDS_truth",
) -> pd.DataFrame:
    """Evaluate human morphologist accuracy (excluding exact 0.5 tie scores per Paper Section 2.3) and AUC."""
    yt_all = df[truth_col].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for col in score_cols:
        scores = df[col].to_numpy(dtype=float)
        non_tie = scores != 0.5
        excluded = int(np.sum(~non_tie))
        acc = float(((scores[non_tie] > 0.5) == (yt_all[non_tie] > 0.5)).mean()) if np.any(non_tie) else float("nan")
        auc = float(roc_auc_score(yt_all, scores)) if len(np.unique(yt_all)) == 2 else float("nan")
        rows.append({
            "evaluator": col,
            "accuracy_cMDS": acc,
            "excluded_ties": excluded,
            "roc_auc": auc,
        })
    return pd.DataFrame(rows)


def plot_roc_curves(
    df: pd.DataFrame,
    score_cols: list[str],
    truth_col: str,
    output_path: str | Path,
) -> Path:
    """Plot overlaid ROC curves with AUC values in the legend."""
    yt = df[truth_col].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
    for col in score_cols:
        sc = df[col].to_numpy(dtype=float)
        auc = roc_auc_score(yt, sc)
        fpr, tpr, _ = roc_curve(yt, sc)
        ax.plot(fpr, tpr, marker="o", markersize=3, lw=1.8, label=f"{col} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", lw=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for cMDS Classification")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_accuracy_boxplot(
    acc_frames: dict[str, pd.DataFrame],
    output_path: str | Path,
    metric_col: str = "accuracy_cMDS",
) -> Path:
    """Plot accuracy distributions across multiple models / evaluators (Fig. 2a / Fig. 3a)."""
    merged: list[pd.DataFrame] = []
    for name, frame in acc_frames.items():
        sub = pd.DataFrame({"model": name, metric_col: frame[metric_col].to_numpy(dtype=float)})
        merged.append(sub)
    plot_df = pd.concat(merged, ignore_index=True)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    sns.boxplot(data=plot_df, x="model", y=metric_col, ax=ax, width=0.45)
    sns.stripplot(data=plot_df, x="model", y=metric_col, ax=ax, color="black", alpha=0.5, size=4)
    ax.set_ylabel("cMDS Classification Accuracy")
    ax.set_xlabel("")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def prepare_blinded_human_eval_set(
    image_dir: str | Path,
    output_dir: str | Path,
    n_evaluators: int = 3,
    seed: int = 42,
) -> Path:
    """Create randomized, de-identified image folders for blinded morphologist grading (Section 2.3)."""
    src = Path(image_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(p.name for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng = np.random.default_rng(seed)
    key_df = pd.DataFrame(index=np.arange(1, len(files) + 1))
    key_df.index.name = "blinded_index"

    for ev in range(1, n_evaluators + 1):
        order = [files[i] for i in rng.permutation(len(files))]
        key_df[f"evaluator_{ev}"] = order
        ev_dir = dst / f"evaluator_{ev:02d}"
        ev_dir.mkdir(parents=True, exist_ok=True)
        for idx, orig_name in enumerate(order, start=1):
            ext = Path(orig_name).suffix
            shutil.copy2(src / orig_name, ev_dir / f"{idx:03d}{ext}")

    key_csv = dst / "blinding_key.csv"
    key_df.to_csv(key_csv, encoding="utf-8")
    return key_csv
