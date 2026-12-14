"""Multietiqueta de sonidos adventicios, one-vs-rest, CV agrupada 5-fold."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_baseline import (  # noqa: E402
    average_precision,
    bootstrap_pr_auc,
    build_matrix,
    fit_logistic,
    predict,
    roc_auc,
    sens_at_spec,
    threshold_for_specificity,
)

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
LAMBDAS = [0.01, 0.1, 1.0, 10.0]

LABELS = {
    "normal": lambda s: s == "Normal",
    "cualquier_adventicio": lambda s: s != "Normal",
    "sibilancias": lambda s: s.isin(["Wheeze", "Wheeze+Crackle"]),
    "crepitantes_finos": lambda s: s.isin(["Fine Crackle", "Wheeze+Crackle"]),
    "crepitantes_gruesos": lambda s: s == "Coarse Crackle",
    "cualquier_crepitante": lambda s: s.isin(
        ["Fine Crackle", "Coarse Crackle", "Wheeze+Crackle"]
    ),
    "roncus": lambda s: s == "Rhonchi",
    "estridor": lambda s: s == "Stridor",
    "tonal": lambda s: s.isin(["Wheeze", "Wheeze+Crackle", "Rhonchi", "Stridor"]),
}


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(PROCESSED / "events_annotated.csv", dtype={"patient_id": str})
    folds = pd.read_csv(PROCESSED / "patient_folds.csv", dtype={"patient_id": str})
    fold_ids = df["patient_id"].map(dict(zip(folds["patient_id"], folds["fold"]))).values.astype(int)
    x = np.load(PROCESSED / "features_mfcc.npz", allow_pickle=False)["X"].astype(float)
    matrix = build_matrix(df, x, demographics=True)

    # Caché de matrices estandarizadas por conjunto de entrenamiento
    z_cache: dict[tuple[int, ...], np.ndarray] = {}

    def standardized(train_mask: np.ndarray) -> np.ndarray:
        key = tuple(sorted(set(fold_ids[train_mask])))
        if key not in z_cache:
            mean = matrix[train_mask].mean(axis=0)
            std = matrix[train_mask].std(axis=0)
            std[std == 0] = 1
            z_cache[key] = (matrix - mean) / std
        return z_cache[key]

    def fit_predict(y: np.ndarray, train_mask: np.ndarray, lam: float) -> np.ndarray:
        z = standardized(train_mask)
        w, b = fit_logistic(z[train_mask], y[train_mask].astype(float), lam)
        return predict(z, w, b)

    predictions = df[["patient_id", "recording_id", "event_label"]].copy()
    predictions["fold"] = fold_ids
    rows = []
    for label, rule in LABELS.items():
        y = rule(df["event_label"]).astype(int).values
        patients_pos = int(df.loc[y == 1, "patient_id"].nunique())
        p_oof = np.full(len(y), np.nan)
        thresholds = np.full(len(y), np.nan)
        chosen = []
        for fold in range(5):
            test_mask = fold_ids == fold
            train_mask = ~test_mask
            if y[train_mask].sum() == 0:
                continue
            inner_scores, inner_preds = {}, {}
            for lam in LAMBDAS:
                p_inner = np.full(len(y), np.nan)
                for inner in sorted(set(fold_ids[train_mask])):
                    val_mask = train_mask & (fold_ids == inner)
                    inner_train = train_mask & (fold_ids != inner)
                    if y[inner_train].sum() == 0:
                        p_inner[val_mask] = 0.0
                    else:
                        p_inner[val_mask] = fit_predict(y, inner_train, lam)[val_mask]
                inner_preds[lam] = p_inner
                inner_scores[lam] = (
                    average_precision(y[train_mask], p_inner[train_mask])
                    if 0 < y[train_mask].sum() < train_mask.sum()
                    else 0.0
                )
            lam = max(inner_scores, key=inner_scores.get)
            chosen.append(lam)
            thresholds[test_mask] = threshold_for_specificity(
                y[train_mask], inner_preds[lam][train_mask], 0.90
            )
            p_oof[test_mask] = fit_predict(y, train_mask, lam)[test_mask]
        predictions[f"y_{label}"] = y
        predictions[f"p_{label}"] = p_oof
        predictions[f"umbral_{label}"] = thresholds
        valid = ~np.isnan(p_oof)
        lo, hi = bootstrap_pr_auc(df[valid], y[valid], p_oof[valid], reps=300)
        pred = p_oof[valid] >= thresholds[valid]
        rows.append(
            {
                "etiqueta": label,
                "pacientes_positivos": patients_pos,
                "eventos_positivos": int(y.sum()),
                "prevalencia_pct": round(float(y.mean() * 100), 2),
                "pr_auc": round(average_precision(y[valid], p_oof[valid]), 4),
                "pr_auc_ic95": f"{lo:.3f}-{hi:.3f}",
                "roc_auc": round(roc_auc(y[valid], p_oof[valid]), 4),
                "sens_espec90": round(sens_at_spec(y[valid], p_oof[valid], 0.90), 4),
                "sensibilidad_umbral": round(
                    float(pred[y[valid] == 1].mean()), 4
                ),
                "especificidad_umbral": round(
                    float((~pred[y[valid] == 0]).mean()), 4
                ),
                "brier": round(float(np.mean((p_oof[valid] - y[valid]) ** 2)), 4),
                "lambdas": ",".join(str(v) for v in chosen),
            }
        )
        print(label, rows[-1], flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "multietiqueta_metricas.csv", index=False)
    predictions.to_csv(PROCESSED / "oof_multilabel_predictions.csv", index=False)

    # ¿Los FP de sibilancias se reconocen como otro adventicio?
    wheeze_pred = predictions["p_sibilancias"].values >= predictions["umbral_sibilancias"].values
    fp_mask = wheeze_pred & (predictions["y_sibilancias"].values == 0)
    rescue_rows = []
    for event_label, group in predictions[fp_mask].groupby("event_label"):
        idx = group.index.values
        rescue_rows.append(
            {
                "etiqueta_real_fp_sibilancias": event_label,
                "fp": int(len(idx)),
                "pct_predicho_adventicio": round(
                    float(
                        (
                            predictions.loc[idx, "p_cualquier_adventicio"].values
                            >= predictions.loc[idx, "umbral_cualquier_adventicio"].values
                        ).mean()
                        * 100
                    ),
                    1,
                ),
                "pct_predicho_tonal": round(
                    float(
                        (
                            predictions.loc[idx, "p_tonal"].values
                            >= predictions.loc[idx, "umbral_tonal"].values
                        ).mean()
                        * 100
                    ),
                    1,
                ),
            }
        )
    rescue = pd.DataFrame(rescue_rows).sort_values("fp", ascending=False)
    rescue.to_csv(REPORTS / "multietiqueta_rescate_fp.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ordered = results.sort_values("pr_auc")
    ax.barh(ordered["etiqueta"], ordered["pr_auc"], label="PR-AUC OOF")
    ax.scatter(
        ordered["prevalencia_pct"] / 100,
        ordered["etiqueta"],
        color="black",
        marker="|",
        s=220,
        label="Prevalencia, azar PR",
    )
    ax.set_xlabel("PR-AUC")
    ax.set_title("Multietiqueta one-vs-rest, CV agrupada 5-fold")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "multietiqueta_pr_auc.png", dpi=160)
    plt.close()

    report = [
        "# Multietiqueta de sonidos adventicios SPRSound",
        "",
        "One-vs-rest con MFCC + edad/sexo/localización, mismos folds agrupados por paciente que el modelo basal. `Wheeze+Crackle` cuenta como sibilancias y como crepitantes. Lambda elegida con predicciones internas OOF en cada fold.",
        "",
        "## Resultados por etiqueta",
        "",
        md(results),
        "",
        "## Qué pasa con los falsos positivos de sibilancias",
        "",
        md(rescue),
        "",
        "## Lectura",
        "",
        "- Las etiquetas agrupadas, cualquier adventicio, tonal y cualquier crepitante, son tareas clínicas distintas de sibilancias estrictas y evitan castigar estridor o roncus como si fueran normal.",
        "- Estridor tiene solo 17 eventos en 3 pacientes: su métrica es descriptiva, no una estimación fiable de generalización.",
        "- Roncus y crepitantes gruesos también son escasos; sus intervalos por paciente son la parte importante del resultado.",
        "- La comparación justa entre etiquetas usa PR-AUC frente a su prevalencia, marcada en la figura.",
    ]
    (REPORTS / "multietiqueta.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(rescue.to_string(index=False))


if __name__ == "__main__":
    main()
