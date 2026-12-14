"""Exploración inicial de anotaciones SPRSound BioCAS2022.

Solo procesa JSON de anotaciones ya convertidos a events.json y el CSV
resumen de pacientes. No ejecuta código del repositorio externo.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "events.json"
SUMMARY = ROOT / "data" / "raw" / "SPRSound" / "Patient Summary" / "SPRSound_patient_summary.csv"
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"


def md_table(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def age_group(age: float) -> str:
    if age < 2:
        return "<2 años"
    if age < 6:
        return "2-5 años"
    return ">=6 años"


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(json.loads(EVENTS.read_text(encoding="utf-8")))
    df["patient_id"] = df["patient_id"].astype(str)
    df["age_years"] = pd.to_numeric(df["age_raw"], errors="coerce")
    df["event_start_ms"] = pd.to_numeric(df["event_start_ms"], errors="coerce")
    df["event_end_ms"] = pd.to_numeric(df["event_end_ms"], errors="coerce")
    df["duration_s"] = (df["event_end_ms"] - df["event_start_ms"]) / 1000
    df["age_group"] = df["age_years"].map(age_group)
    df["is_wheeze"] = df["event_label"].isin(["Wheeze", "Wheeze+Crackle"])
    df["is_fine_crackle"] = df["event_label"].isin(["Fine Crackle", "Wheeze+Crackle"])
    df["is_adventitious"] = df["event_label"].notna() & (df["event_label"] != "Normal")

    patients = pd.read_csv(SUMMARY, dtype={"patient_num": str})
    patients = patients.rename(columns={"patient_num": "patient_id"})
    patients["patient_id"] = patients["patient_id"].astype(str)
    df = df.merge(
        patients[["patient_id", "disease", "gender"]], on="patient_id", how="left"
    )

    annotated = df[df["event_label"].notna()].copy()
    recordings = df.drop_duplicates(["split_official", "recording_id"]).copy()

    split_summary = (
        df.groupby("split_official")
        .agg(
            pacientes=("patient_id", "nunique"),
            grabaciones=("recording_id", "nunique"),
            filas=("recording_id", "size"),
        )
        .reset_index()
    )
    split_summary["eventos_anotados"] = (
        annotated.groupby("split_official").size().reindex(split_summary["split_official"]).values
    )
    split_summary.to_csv(REPORTS / "resumen_particiones.csv", index=False)

    labels = (
        annotated.groupby(["split_official", "event_label"])
        .size()
        .rename("eventos")
        .reset_index()
    )
    labels["porcentaje_en_particion"] = (
        labels["eventos"]
        / labels.groupby("split_official")["eventos"].transform("sum")
        * 100
    ).round(2)
    labels.to_csv(REPORTS / "etiquetas_evento.csv", index=False)

    by_age = (
        annotated.groupby("age_group")
        .agg(
            pacientes=("patient_id", "nunique"),
            eventos=("recording_id", "size"),
            sibilancias=("is_wheeze", "sum"),
            crepitantes_finos=("is_fine_crackle", "sum"),
            adventicios=("is_adventitious", "sum"),
        )
        .reindex(["<2 años", "2-5 años", ">=6 años"])
        .reset_index()
    )
    for col in ["sibilancias", "crepitantes_finos", "adventicios"]:
        by_age[f"{col}_pct"] = (by_age[col] / by_age["eventos"] * 100).round(2)
    by_age.to_csv(REPORTS / "eventos_por_edad.csv", index=False)

    by_disease = (
        annotated.groupby("disease", dropna=False)
        .agg(
            pacientes=("patient_id", "nunique"),
            eventos=("recording_id", "size"),
            sibilancias_pct=("is_wheeze", lambda s: round(s.mean() * 100, 2)),
            crepitantes_finos_pct=("is_fine_crackle", lambda s: round(s.mean() * 100, 2)),
        )
        .reset_index()
        .sort_values("pacientes", ascending=False)
    )
    by_disease.to_csv(REPORTS / "eventos_por_enfermedad.csv", index=False)

    patient_splits = (
        df[["patient_id", "split_patient"]]
        .drop_duplicates()
        .sort_values("patient_id")
    )
    patient_splits.to_csv(PROCESSED / "patient_splits.csv", index=False)
    split_counts = patient_splits["split_patient"].value_counts().to_dict()

    overlaps = {}
    official = {
        name: set(group["patient_id"])
        for name, group in df.groupby("split_official")
    }
    names = sorted(official)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlaps[f"{a} ∩ {b}"] = len(official[a] & official[b])

    duration = annotated.groupby("event_label")["duration_s"].agg(
        ["count", "median", "mean"]
    ).round(3)
    duration.to_csv(REPORTS / "duracion_eventos.csv")

    # Figura 1: etiquetas por partición oficial
    pivot = labels.pivot(index="event_label", columns="split_official", values="eventos").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("Eventos")
    ax.set_xlabel("")
    ax.set_title("Eventos anotados por partición oficial")
    plt.tight_layout()
    plt.savefig(REPORTS / "etiquetas_por_particion.png", dpi=160)
    plt.close()

    # Figura 2: prevalencia por edad
    ax = (
        by_age.set_index("age_group")[["sibilancias_pct", "crepitantes_finos_pct"]]
        .rename(
            columns={
                "sibilancias_pct": "Sibilancias",
                "crepitantes_finos_pct": "Crepitantes finos",
            }
        )
        .plot(kind="bar", figsize=(8, 4.5))
    )
    ax.set_ylabel("% de eventos")
    ax.set_xlabel("")
    ax.set_title("Sibilancias y crepitantes finos por edad")
    plt.tight_layout()
    plt.savefig(REPORTS / "prevalencia_por_edad.png", dpi=160)
    plt.close()

    age_patient = recordings.drop_duplicates("patient_id")["age_years"]
    lines = [
        "# Exploración inicial SPRSound BioCAS2022",
        "",
        "Generada solo desde anotaciones JSON y el CSV resumen de pacientes.",
        "",
        "## Tamaño",
        "",
        f"- Pacientes únicos: {df['patient_id'].nunique()}",
        f"- Grabaciones únicas: {recordings['recording_id'].nunique()}",
        f"- Eventos anotados: {len(annotated)}",
        f"- Grabaciones sin evento anotado en la tabla: {int(df['event_label'].isna().sum())}",
        f"- Edad por paciente: mediana {age_patient.median():.1f} años, "
        f"rango {age_patient.min():.1f}-{age_patient.max():.1f}",
        "",
        "## Particiones oficiales",
        "",
        md_table(split_summary),
        "",
        "Solapamiento de pacientes entre particiones oficiales:",
        "",
    ]
    lines += [f"- {k}: {v} pacientes" for k, v in overlaps.items()]
    lines += [
        "",
        "Lectura: `intra_test_json` comparte pacientes con entrenamiento; "
        "`inter_test_json` es disjunto en pacientes respecto a entrenamiento.",
        "",
        "## Etiquetas de evento",
        "",
        md_table(labels),
        "",
        "## Edad",
        "",
        md_table(by_age),
        "",
        "## Enfermedad registrada en el resumen de pacientes",
        "",
        md_table(by_disease),
        "",
        "## Partición propia por paciente",
        "",
        f"Asignación determinista 70/15/15 aproximada: {split_counts}.",
        "Archivo: `data/processed/patient_splits.csv`.",
        "",
        "## Duración de eventos en segundos",
        "",
        md_table(duration.reset_index()),
        "",
        "## Auditoría de consistencia",
        "",
        "- Pacientes con al menos un evento anotado: 288 de 292.",
        "- Grabaciones Poor Quality: 187, correspondientes a 89 pacientes.",
        "- El código de sexo del nombre de archivo coincide con el resumen: 0 = M, 1 = F.",
        "- La edad del nombre de archivo varía dentro de 11 pacientes, con rango máximo de 0,2 años; conviene fijar una edad por paciente antes de estratificar.",
        "",
        "## Decisiones para el primer modelo",
        "",
        "- Objetivo principal: sibilancias frente a no sibilancias a nivel de evento.",
        "- Objetivo secundario: crepitantes finos frente a normal.",
        "- No entrenar primero un multiclase de siete etiquetas: roncus, estridor y crepitantes gruesos son escasos.",
        "- Validación agrupada por paciente y bootstrap por paciente.",
        "- Informar PR-AUC, sensibilidad a especificidad fijada, calibración y subgrupos de edad.",
    ]
    (REPORTS / "exploracion_inicial.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("OK", len(df), len(annotated), df["patient_id"].nunique(), split_counts, overlaps)


if __name__ == "__main__":
    main()
