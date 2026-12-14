"""Validación cruzada agrupada estratificada 5-fold por paciente.

Selección de lambda y calibración de Platt dentro de cada fold externo
mediante predicciones internas out-of-fold agrupadas.
"""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_baseline import (  # noqa: E402
    average_precision,
    bootstrap_pr_auc,
    build_matrix,
    calibration,
    fit_logistic,
    metrics,
    pr_curve,
    predict,
    roc_auc,
    roc_curve,
    threshold_for_specificity,
)

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
SEED = 20261214
LAMBDAS = [0.01, 0.03, 0.1, 1.0, 10.0]


def hash_key(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def assign_folds(df: pd.DataFrame, y: np.ndarray, n_folds: int = 5) -> dict[str, int]:
    work = df.copy()
    work["y"] = y
    work["age_years"] = pd.to_numeric(work["age_raw"], errors="coerce")
    patients = (
        work.groupby("patient_id")
        .agg(age=("age_years", "median"), wheeze=("y", "sum"))
        .reset_index()
    )
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for _, row in patients.iterrows():
        age_group = "<2" if row["age"] < 2 else "2-5" if row["age"] < 6 else ">=6"
        burden = "0" if row["wheeze"] == 0 else "1-9" if row["wheeze"] < 10 else ">=10"
        strata[(age_group, burden)].append(str(row["patient_id"]))
    folds: dict[str, int] = {}
    for members in strata.values():
        ordered = sorted(members, key=hash_key)
        for i, patient_id in enumerate(ordered):
            folds[patient_id] = i % n_folds
    return folds


def fit_predict(
    matrix: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    lam: float,
) -> np.ndarray:
    mean = matrix[train_mask].mean(axis=0)
    std = matrix[train_mask].std(axis=0)
    std[std == 0] = 1
    z = (matrix - mean) / std
    w, b = fit_logistic(z[train_mask], y[train_mask].astype(float), lam)
    return predict(z, w, b)


def inner_oof(
    matrix: np.ndarray,
    y: np.ndarray,
    outer_train_mask: np.ndarray,
    fold_ids: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Predicciones internas OOF usando los otros folds como validación."""
    p = np.full(len(y), np.nan)
    inner_folds = sorted(set(fold_ids[outer_train_mask]))
    for inner in inner_folds:
        val_mask = outer_train_mask & (fold_ids == inner)
        train_mask = outer_train_mask & (fold_ids != inner)
        p[val_mask] = fit_predict(matrix, y, train_mask, lam)[val_mask]
    return p


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED / "events_annotated.csv", dtype={"patient_id": str})
    x = np.load(PROCESSED / "features_mfcc.npz", allow_pickle=False)["X"].astype(float)
    y = df["event_label"].isin(["Wheeze", "Wheeze+Crackle"]).astype(int).values
    fold_map = assign_folds(df, y, n_folds=5)
    fold_ids = df["patient_id"].map(fold_map).values.astype(int)
    pd.DataFrame(
        [{"patient_id": pid, "fold": fold} for pid, fold in sorted(fold_map.items())]
    ).to_csv(PROCESSED / "patient_folds.csv", index=False)

    fold_summary = (
        df.assign(fold=fold_ids, y=y)
        .groupby("fold")
        .agg(pacientes=("patient_id", "nunique"), eventos=("y", "size"), positivos=("y", "sum"))
        .reset_index()
    )
    fold_summary["prevalencia_pct"] = (
        fold_summary["positivos"] / fold_summary["eventos"] * 100
    ).round(2)
    print(fold_summary.to_string(index=False))

    oof = df[["patient_id", "recording_id", "event_label", "age_raw", "split_official"]].copy()
    oof["fold"] = fold_ids
    oof["y"] = y
    rows = []

    for demographics, label in [(False, "audio"), (True, "audio+demografía")]:
        matrix = build_matrix(df, x, demographics)
        p_raw = np.full(len(y), np.nan)
        p_cal = np.full(len(y), np.nan)
        thresholds = np.full(len(y), np.nan)
        chosen_lambdas = []
        for fold in range(5):
            test_mask = fold_ids == fold
            train_mask = ~test_mask
            inner_scores = {}
            inner_preds = {}
            for lam in LAMBDAS:
                p_inner = inner_oof(matrix, y, train_mask, fold_ids, lam)
                inner_preds[lam] = p_inner
                inner_scores[lam] = average_precision(y[train_mask], p_inner[train_mask])
            lam = max(inner_scores, key=inner_scores.get)
            chosen_lambdas.append(lam)
            p_inner = inner_preds[lam]
            threshold = threshold_for_specificity(y[train_mask], p_inner[train_mask], 0.90)
            # Calibración de Platt sobre predicciones internas OOF
            z_inner = logit(np.clip(p_inner[train_mask], 1e-6, 1 - 1e-6)).reshape(-1, 1)
            cal_w, cal_b = fit_logistic(z_inner, y[train_mask].astype(float), lam=1e-6)
            p_test = fit_predict(matrix, y, train_mask, lam)
            p_raw[test_mask] = p_test[test_mask]
            z_test = logit(np.clip(p_test[test_mask], 1e-6, 1 - 1e-6))
            p_cal[test_mask] = expit(cal_w[0] * z_test + cal_b)
            thresholds[test_mask] = threshold
            print(
                f"{label} fold={fold} lambda={lam} PR-AUC interna={inner_scores[lam]:.4f} "
                f"PR-AUC test={average_precision(y[test_mask], p_raw[test_mask]):.4f}"
            )
            row = metrics(
                f"{label} | fold {fold}", df[test_mask], y[test_mask], p_raw[test_mask], threshold
            )
            row["lambda"] = lam
            rows.append(row)

        suffix = "audio" if not demographics else "audio_demo"
        oof[f"p_{suffix}"] = p_raw
        oof[f"p_{suffix}_calibrada"] = p_cal
        oof[f"umbral_{suffix}"] = thresholds

        for cal_label, p in [("sin calibrar", p_raw), ("calibrada Platt", p_cal)]:
            # Umbral pooled descriptivo a partir de umbrales por fold: mediana
            row = metrics(
                f"{label} | OOF pooled {cal_label}",
                df,
                y,
                p,
                float(np.median(thresholds)),
            )
            lo, hi = bootstrap_pr_auc(df, y, p)
            row["pr_auc_ic95"] = f"{lo:.3f}-{hi:.3f}"
            row["lambda"] = ",".join(str(v) for v in chosen_lambdas)
            rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "cv5_metricas.csv", index=False)
    oof.to_csv(PROCESSED / "oof_predictions.csv", index=False)

    # Subgrupos edad pooled audio+demografía calibrada
    df["age_years"] = pd.to_numeric(df["age_raw"], errors="coerce")
    df["age_group"] = pd.cut(
        df["age_years"], bins=[-1, 2, 6, 100], labels=["<2 años", "2-5 años", ">=6 años"]
    )
    p = oof["p_audio_demo_calibrada"].values
    subgroup_rows = []
    for group, sub in df.groupby("age_group", observed=True):
        idx = sub.index.values
        subgroup_rows.append(
            {
                "edad": str(group),
                "pacientes": int(sub["patient_id"].nunique()),
                "eventos": int(len(idx)),
                "positivos": int(y[idx].sum()),
                "prevalencia_pct": round(float(y[idx].mean() * 100), 2),
                "pr_auc": round(average_precision(y[idx], p[idx]), 4),
                "roc_auc": round(roc_auc(y[idx], p[idx]), 4),
                "brier": round(float(np.mean((p[idx] - y[idx]) ** 2)), 4),
            }
        )
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups.to_csv(REPORTS / "cv5_edad.csv", index=False)

    # Figura curvas pooled y PR-AUC por fold
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for col, name in [
        ("p_audio", "Audio"),
        ("p_audio_demo", "Audio+demografía"),
        ("p_audio_demo_calibrada", "Audio+demografía calibrada"),
    ]:
        pp = oof[col].values
        fpr, tpr = roc_curve(y, pp)
        axes[0].plot(fpr, tpr, label=name)
        recall, precision = pr_curve(y, pp)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_xlabel("1 - especificidad")
    axes[0].set_ylabel("Sensibilidad")
    axes[0].set_title("ROC OOF")
    axes[1].set_xlabel("Sensibilidad")
    axes[1].set_ylabel("Precisión (VPP)")
    axes[1].set_title("Precisión-sensibilidad OOF")
    fold_rows = results[results["evaluacion"].str.contains(r"\| fold")].copy()
    fold_rows["modelo"] = fold_rows["evaluacion"].str.split(" |", regex=False).str[0]
    for label, group in fold_rows.groupby("modelo"):
        axes[2].plot(range(len(group)), group["pr_auc"].values, marker="o", label=label)
    axes[2].set_xticks(range(5))
    axes[2].set_xlabel("Fold")
    axes[2].set_ylabel("PR-AUC")
    axes[2].set_title("PR-AUC por fold")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "cv5_curvas.png", dpi=160)
    plt.close()

    report = [
        "# Validación cruzada agrupada 5-fold SPRSound",
        "",
        "Folds estratificados por paciente según grupo de edad y carga de sibilancias. Lambda y calibración de Platt se eligen solo con predicciones internas out-of-fold de cada fold externo.",
        "",
        "## Folds",
        "",
        md(fold_summary),
        "",
        "## Métricas",
        "",
        md(results),
        "",
        "## Edad, OOF audio+demografía calibrada",
        "",
        md(subgroups),
        "",
        "## Lectura",
        "",
        "- El resultado pooled OOF usa cada evento una sola vez como prueba, siempre con su paciente fuera del entrenamiento.",
        "- La calibración de Platt se ajusta dentro de cada fold externo, sin usar el fold de prueba.",
        "- Comparar PR-AUC con la prevalencia global de sibilancias, 9,89 %.",
    ]
    (REPORTS / "cv5.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(results.to_string(index=False))
    print(subgroups.to_string(index=False))


if __name__ == "__main__":
    main()
