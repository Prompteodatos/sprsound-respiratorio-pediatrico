"""Modelo basal de sibilancias: regresión logística penalizada sobre MFCC.

Compara partición propia por paciente y particiones oficiales inter/intra.
No ejecuta código del repositorio externo.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
RNG = np.random.default_rng(20261214)


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p)
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / max(y.sum(), 1))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # Rangos medios para empates
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def fit_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    n, d = x.shape

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:d], theta[d]
        z = x @ w + b
        # log-loss estable
        loss = np.mean(np.logaddexp(0, z) - y * z) + lam / n * np.sum(w**2)
        p = expit(z)
        grad_w = x.T @ (p - y) / n + 2 * lam / n * w
        grad_b = np.mean(p - y)
        return loss, np.append(grad_w, grad_b)

    result = minimize(
        objective,
        np.zeros(d + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not result.success:
        print("Aviso optimización:", result.message)
    return result.x[:d], float(result.x[d])


def predict(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return expit(x @ w + b)


def threshold_for_specificity(y: np.ndarray, p: np.ndarray, target: float) -> float:
    candidates = np.unique(np.quantile(p, np.linspace(0, 1, 1001)))
    best = candidates[-1]
    for t in candidates:
        spec = np.mean(p[y == 0] < t)
        if spec >= target:
            best = t
            break
    return float(best)


def sens_at_spec(y: np.ndarray, p: np.ndarray, target: float) -> float:
    t = threshold_for_specificity(y, p, target)
    return float(np.mean(p[y == 1] >= t))


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    z = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    w, b = fit_logistic(z, y.astype(float), lam=1e-6)
    return float(b), float(w[0])


def metrics(name: str, frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    intercept, slope = calibration(y, p)
    return {
        "evaluacion": name,
        "pacientes": int(frame["patient_id"].nunique()),
        "eventos": int(len(y)),
        "prevalencia_pct": round(float(y.mean() * 100), 2),
        "pr_auc": round(average_precision(y, p), 4),
        "roc_auc": round(roc_auc(y, p), 4),
        "brier": round(float(np.mean((p - y) ** 2)), 4),
        "calib_intercepto": round(intercept, 3),
        "calib_pendiente": round(slope, 3),
        "sens_espec90": round(sens_at_spec(y, p, 0.90), 4),
        "sens_espec80": round(sens_at_spec(y, p, 0.80), 4),
        "umbral_validacion": round(float(threshold), 4),
        "sensibilidad": round(tp / max(tp + fn, 1), 4),
        "especificidad": round(tn / max(tn + fp, 1), 4),
        "vpp": round(tp / max(tp + fp, 1), 4),
        "vpn": round(tn / max(tn + fn, 1), 4),
    }


def bootstrap_pr_auc(frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, reps: int = 500) -> tuple[float, float]:
    patients = frame["patient_id"].unique()
    index_by_patient = {
        patient: np.where(frame["patient_id"].values == patient)[0] for patient in patients
    }
    values = []
    for _ in range(reps):
        sampled = RNG.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate([index_by_patient[patient] for patient in sampled])
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            continue
        values.append(average_precision(y[idx], p[idx]))
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def roc_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.quantile(p, np.linspace(0, 1, 501))[::-1]
    tpr = [np.mean(p[y == 1] >= t) for t in thresholds]
    fpr = [np.mean(p[y == 0] >= t) for t in thresholds]
    return np.array(fpr), np.array(tpr)


def pr_curve(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.quantile(p, np.linspace(0, 1, 501))[::-1]
    recall, precision = [], []
    for t in thresholds:
        pred = p >= t
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        recall.append(tp / max(y.sum(), 1))
        precision.append(tp / max(tp + fp, 1))
    return np.array(recall), np.array(precision)


def build_matrix(df: pd.DataFrame, x_audio: np.ndarray, demographics: bool) -> np.ndarray:
    if not demographics:
        return x_audio
    age = pd.to_numeric(df["age_raw"], errors="coerce").fillna(4.8).values.reshape(-1, 1)
    sex = (df["sex_raw"].astype(str) == "1").astype(float).values.reshape(-1, 1)
    locations = pd.get_dummies(df["location_raw"], prefix="loc").reindex(
        columns=["loc_p1", "loc_p2", "loc_p3", "loc_p4"], fill_value=0
    ).values.astype(float)
    return np.hstack([x_audio, age, sex, locations])


def train_eval(
    df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    demographics: bool,
) -> tuple[dict, dict[str, np.ndarray], float]:
    matrix = build_matrix(df, x, demographics)
    mean = matrix[train_mask].mean(axis=0)
    std = matrix[train_mask].std(axis=0)
    std[std == 0] = 1
    z = (matrix - mean) / std
    best = None
    for lam in [0.01, 0.03, 0.1, 1.0, 10.0, 100.0]:
        w, b = fit_logistic(z[train_mask], y[train_mask].astype(float), lam)
        p_val = predict(z[val_mask], w, b)
        score = average_precision(y[val_mask], p_val)
        print(f"demografia={demographics} lambda={lam} PR-AUC validación={score:.4f}")
        if best is None or score > best[0]:
            best = (score, lam, w, b, p_val)
    _, lam, w, b, p_val = best
    threshold = threshold_for_specificity(y[val_mask], p_val, 0.90)
    predictions = predict(z, w, b)
    info = {"lambda": lam, "pr_auc_validacion": round(float(best[0]), 4)}
    return info, {"all": predictions}, threshold


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED / "events_annotated.csv", dtype={"patient_id": str})
    data = np.load(PROCESSED / "features_mfcc.npz", allow_pickle=False)
    x = data["X"].astype(float)
    y = df["event_label"].isin(["Wheeze", "Wheeze+Crackle"]).astype(int).values
    print(f"X={x.shape} positivos={y.sum()} prevalencia={y.mean():.4f}")

    own_train = (df["split_patient"] == "train").values
    own_val = (df["split_patient"] == "validation").values
    own_test = (df["split_patient"] == "test").values

    rows = []
    curves = {}
    for demographics, label in [(False, "audio"), (True, "audio+edad/sexo/localización")]:
        info, preds, threshold = train_eval(df, x, y, own_train, own_val, demographics)
        p = preds["all"]
        for split_name, mask in [("validación propia", own_val), ("prueba propia", own_test)]:
            row = metrics(
                f"{label} | {split_name}", df[mask], y[mask], p[mask], threshold
            )
            row.update(info)
            if split_name == "prueba propia":
                lo, hi = bootstrap_pr_auc(df[mask], y[mask], p[mask])
                row["pr_auc_ic95"] = f"{lo:.3f}-{hi:.3f}"
            rows.append(row)
        if demographics:
            curves["Prueba propia"] = (y[own_test], p[own_test])
            own_p, own_threshold = p, threshold

    # Modelo oficial: entrena solo con train2022; lambda y umbral se fijan
    # en pacientes de validación propia que también están en train2022 no es
    # posible sin fuga de selección, así que se reutiliza lambda del modelo
    # propio con demografía y umbral de su validación como regla prespecificada.
    official_train = (df["split_official"] == "train2022").values
    matrix = build_matrix(df, x, True)
    mean, std = matrix[official_train].mean(axis=0), matrix[official_train].std(axis=0)
    std[std == 0] = 1
    z = (matrix - mean) / std
    # lambda elegido arriba para audio+demografía
    lam = [r["lambda"] for r in rows if r["evaluacion"].startswith("audio+")][0]
    w, b = fit_logistic(z[official_train], y[official_train].astype(float), float(lam))
    p_official = predict(z, w, b)
    for split_name, official in [
        ("inter oficial", "inter_test_json"),
        ("intra oficial", "intra_test_json"),
    ]:
        mask = (df["split_official"] == official).values
        row = metrics(
            f"audio+edad/sexo/localización | {split_name}",
            df[mask],
            y[mask],
            p_official[mask],
            own_threshold,
        )
        row["lambda"] = lam
        lo, hi = bootstrap_pr_auc(df[mask], y[mask], p_official[mask])
        row["pr_auc_ic95"] = f"{lo:.3f}-{hi:.3f}"
        rows.append(row)
        curves[split_name.capitalize()] = (y[mask], p_official[mask])

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "modelo_basal_metricas.csv", index=False)

    # Subgrupos de edad en prueba propia e inter oficial
    df["age_years"] = pd.to_numeric(df["age_raw"], errors="coerce")
    df["age_group"] = pd.cut(
        df["age_years"], bins=[-1, 2, 6, 100], labels=["<2 años", "2-5 años", ">=6 años"]
    )
    subgroup_rows = []
    for eval_name, mask, p in [
        ("prueba propia", own_test, own_p),
        ("inter oficial", (df["split_official"] == "inter_test_json").values, p_official),
    ]:
        for group, sub in df[mask].groupby("age_group", observed=True):
            idx = sub.index.values
            if y[idx].sum() == 0 or y[idx].sum() == len(idx):
                continue
            subgroup_rows.append(
                {
                    "evaluacion": eval_name,
                    "edad": str(group),
                    "pacientes": int(sub["patient_id"].nunique()),
                    "eventos": int(len(idx)),
                    "prevalencia_pct": round(float(y[idx].mean() * 100), 2),
                    "pr_auc": round(average_precision(y[idx], p[idx]), 4),
                    "roc_auc": round(roc_auc(y[idx], p[idx]), 4),
                }
            )
    subgroups = pd.DataFrame(subgroup_rows)
    subgroups.to_csv(REPORTS / "modelo_basal_edad.csv", index=False)

    # Figuras
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, (yy, pp) in curves.items():
        fpr, tpr = roc_curve(yy, pp)
        axes[0].plot(fpr, tpr, label=name)
        recall, precision = pr_curve(yy, pp)
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_xlabel("1 - especificidad")
    axes[0].set_ylabel("Sensibilidad")
    axes[0].set_title("ROC")
    axes[1].set_xlabel("Sensibilidad")
    axes[1].set_ylabel("Precisión (VPP)")
    axes[1].set_title("Precisión-sensibilidad")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "modelo_basal_curvas.png", dpi=160)
    plt.close()

    # Calibración prueba propia por deciles de probabilidad
    cal = pd.DataFrame({"y": y[own_test], "p": own_p[own_test]})
    cal["bin"] = pd.qcut(cal["p"], 10, duplicates="drop")
    cal_summary = cal.groupby("bin", observed=True).agg(
        p_media=("p", "mean"), observado=("y", "mean"), n=("y", "size")
    )
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.plot(cal_summary["p_media"], cal_summary["observado"], marker="o")
    plt.xlabel("Probabilidad predicha media")
    plt.ylabel("Proporción observada de sibilancias")
    plt.title("Calibración en prueba propia")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "modelo_basal_calibracion.png", dpi=160)
    plt.close()

    def md(frame: pd.DataFrame) -> str:
        cols = [str(c) for c in frame.columns]
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in frame.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
        return "\n".join(lines)

    report = [
        "# Modelo basal de sibilancias SPRSound",
        "",
        "Regresión logística penalizada sobre MFCC, delta y delta-delta resumidos por evento, con rasgos espectrales. Objetivo: sibilancias (Wheeze o Wheeze+Crackle) frente al resto de eventos anotados.",
        "",
        "## Resultados",
        "",
        md(results),
        "",
        "## Subgrupos de edad",
        "",
        md(subgroups),
        "",
        "## Lectura",
        "",
        "- La comparación audio frente a audio+edad/sexo/localización cuantifica cuánto aporta la demografía, en especial la edad, más allá del sonido.",
        "- Inter oficial es inter-paciente; intra oficial comparte pacientes con el entrenamiento oficial y puede sobrestimar el rendimiento en niños nuevos.",
        "- PR-AUC debe leerse junto a la prevalencia de cada partición, muy distinta entre inter e intra.",
        "- Es un modelo basal de eventos de auscultación, no un diagnóstico de asma ni una validación clínica.",
    ]
    (REPORTS / "modelo_basal.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(results.to_string(index=False))
    print(subgroups.to_string(index=False))


if __name__ == "__main__":
    main()
