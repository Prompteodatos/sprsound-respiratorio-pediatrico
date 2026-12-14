"""Modelo jerárquico: adventicio -> subtipo.

P(subtipo) = P(adventicio) * P(subtipo | adventicio).
La etapa 1 reutiliza predicciones OOF multietiqueta; la etapa 2 se entrena
solo con eventos adventicios de los folds de entrenamiento.
"""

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
)

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
LAMBDAS = [0.01, 0.1, 1.0, 10.0]
SUBTYPES = {
    "tonal": "p_tonal",
    "sibilancias": "p_sibilancias",
    "crepitantes_finos": "p_crepitantes_finos",
    "cualquier_crepitante": "p_cualquier_crepitante",
    "roncus": "p_roncus",
}


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(PROCESSED / "events_annotated.csv", dtype={"patient_id": str})
    multi = pd.read_csv(PROCESSED / "oof_multilabel_predictions.csv", dtype={"patient_id": str})
    fold_ids = multi["fold"].values.astype(int)
    x = np.load(PROCESSED / "features_mfcc.npz", allow_pickle=False)["X"].astype(float)
    matrix = build_matrix(df, x, demographics=True)
    y_adv = multi["y_cualquier_adventicio"].values.astype(int)
    p_adv = multi["p_cualquier_adventicio"].values
    gate_threshold = multi["umbral_cualquier_adventicio"].values
    gate = p_adv >= gate_threshold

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

    out = multi[["patient_id", "recording_id", "event_label", "fold"]].copy()
    out["p_adventicio"] = p_adv
    rows = []
    gate_rows = []
    for subtype, direct_col in SUBTYPES.items():
        y = multi[f"y_{subtype}"].values.astype(int)
        p_cond = np.full(len(y), np.nan)
        chosen = []
        for fold in range(5):
            test_mask = fold_ids == fold
            train_mask = (~test_mask) & (y_adv == 1)
            inner_scores = {}
            for lam in LAMBDAS:
                p_inner = np.full(len(y), np.nan)
                for inner in sorted(set(fold_ids[train_mask])):
                    val_mask = train_mask & (fold_ids == inner)
                    inner_train = train_mask & (fold_ids != inner)
                    if y[inner_train].sum() == 0:
                        p_inner[val_mask] = 0.0
                    else:
                        p_inner[val_mask] = fit_predict(y, inner_train, lam)[val_mask]
                inner_scores[lam] = average_precision(y[train_mask], p_inner[train_mask])
            lam = max(inner_scores, key=inner_scores.get)
            chosen.append(lam)
            p_cond[test_mask] = fit_predict(y, train_mask, lam)[test_mask]
        p_hier = p_adv * p_cond
        p_direct = multi[direct_col].values
        out[f"p_{subtype}_condicional"] = p_cond
        out[f"p_{subtype}_jerarquico"] = p_hier
        out[f"y_{subtype}"] = y
        for model, p in [("directo", p_direct), ("jerárquico", p_hier)]:
            lo, hi = bootstrap_pr_auc(df, y, p, reps=300)
            rows.append(
                {
                    "subtipo": subtype,
                    "modelo": model,
                    "prevalencia_pct": round(float(y.mean() * 100), 2),
                    "pr_auc": round(average_precision(y, p), 4),
                    "pr_auc_ic95": f"{lo:.3f}-{hi:.3f}",
                    "roc_auc": round(roc_auc(y, p), 4),
                    "sens_espec90": round(sens_at_spec(y, p, 0.90), 4),
                    "brier": round(float(np.mean((p - y) ** 2)), 4),
                }
            )
        # Rendimiento condicional solo dentro de adventicios reales
        adv_mask = y_adv == 1
        gate_rows.append(
            {
                "subtipo": subtype,
                "positivos": int(y.sum()),
                "pct_positivos_pasa_puerta": round(float(gate[y == 1].mean() * 100), 1),
                "pr_auc_condicional_en_adventicios": round(
                    average_precision(y[adv_mask], p_cond[adv_mask]), 4
                ),
                "prevalencia_en_adventicios_pct": round(
                    float(y[adv_mask].mean() * 100), 1
                ),
                "lambdas_etapa2": ",".join(str(v) for v in chosen),
            }
        )
        print(subtype, rows[-2], rows[-1], gate_rows[-1], flush=True)

    results = pd.DataFrame(rows)
    gate_table = pd.DataFrame(gate_rows)
    results.to_csv(REPORTS / "jerarquico_metricas.csv", index=False)
    gate_table.to_csv(REPORTS / "jerarquico_puerta.csv", index=False)
    out.to_csv(PROCESSED / "oof_hierarchical_predictions.csv", index=False)

    pivot = results.pivot(index="subtipo", columns="modelo", values="pr_auc")
    fig, ax = plt.subplots(figsize=(9, 5))
    xpos = np.arange(len(pivot))
    ax.bar(xpos - 0.2, pivot["directo"], width=0.4, label="Directo")
    ax.bar(xpos + 0.2, pivot["jerárquico"], width=0.4, label="Jerárquico")
    ax.set_xticks(xpos, pivot.index, rotation=20)
    ax.set_ylabel("PR-AUC OOF")
    ax.set_title("Directo frente a jerárquico adventicio → subtipo")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "jerarquico_pr_auc.png", dpi=160)
    plt.close()

    report = [
        "# Modelo jerárquico adventicio → subtipo",
        "",
        "P(subtipo) = P(adventicio) × P(subtipo | adventicio). Etapa 1: modelo OOF de cualquier adventicio. Etapa 2: entrenada solo con eventos adventicios de cada fold de entrenamiento, lambda elegida con predicciones internas agrupadas.",
        "",
        "## Directo frente a jerárquico",
        "",
        md(results),
        "",
        "## Puerta de adventicio y etapa condicional",
        "",
        md(gate_table),
        "",
        "## Lectura",
        "",
        "- La puerta se evalúa al umbral de especificidad 90 % de la etapa 1: el porcentaje de positivos que la pasa es el techo de sensibilidad si se usa como filtro duro.",
        "- La probabilidad jerárquica no usa filtro duro; multiplica probabilidades, así que puede recuperar eventos con P(adventicio) moderada si el subtipo condicional es claro.",
        "- La comparación principal es PR-AUC OOF frente al modelo directo multietiqueta con los mismos folds.",
    ]
    (REPORTS / "jerarquico.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
