"""Análisis de errores OOF del modelo basal de sibilancias."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from extract_features import mel_filterbank, read_wav_pcm16  # noqa: E402
from train_baseline import average_precision, roc_auc  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ERROR_DIR = REPORTS / "errores"


def md(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in frame.columns) + " |")
    return "\n".join(lines)


def group_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in df.groupby(column, observed=True, dropna=False):
        positives = group[group["y"] == 1]
        negatives = group[group["y"] == 0]
        rows.append(
            {
                column: value,
                "pacientes": int(group["patient_id"].nunique()),
                "eventos": int(len(group)),
                "positivos": int(len(positives)),
                "prevalencia_pct": round(float(group["y"].mean() * 100), 2),
                "fn": int((positives["outcome"] == "FN").sum()),
                "fn_pct_positivos": round(
                    float((positives["outcome"] == "FN").mean() * 100), 2
                )
                if len(positives)
                else np.nan,
                "fp": int((negatives["outcome"] == "FP").sum()),
                "fp_pct_negativos": round(
                    float((negatives["outcome"] == "FP").mean() * 100), 2
                )
                if len(negatives)
                else np.nan,
                "pr_auc": round(average_precision(group["y"].values, group["p"].values), 4)
                if 0 < group["y"].sum() < len(group)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_wav(path: Path, audio: np.ndarray, sr: int = 8000) -> None:
    pcm = np.clip(audio, -1, 1)
    data = (pcm * 32767).astype("<i2").tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
    header += b"data" + struct.pack("<I", len(data))
    path.write_bytes(header + data)


def spectrogram(audio: np.ndarray, sr: int = 8000) -> np.ndarray:
    frame_len, hop = int(0.025 * sr), int(0.010 * sr)
    if len(audio) < frame_len:
        audio = np.pad(audio, (0, frame_len - len(audio)))
    n_frames = 1 + max(0, (len(audio) - frame_len) // hop)
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop, audio.strides[0]),
    ).copy()
    frames *= np.hamming(frame_len)
    n_fft = 512
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel = power @ mel_filterbank(sr, n_fft, n_mels=64).T
    return np.log10(mel + 1e-10).T


def main() -> None:
    ERROR_DIR.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(PROCESSED / "events_annotated.csv", dtype={"patient_id": str})
    oof = pd.read_csv(PROCESSED / "oof_predictions.csv", dtype={"patient_id": str})
    df = events.copy()
    df["fold"] = oof["fold"].values
    df["y"] = oof["y"].values
    df["p"] = oof["p_audio_demo"].values
    df["p_calibrada"] = oof["p_audio_demo_calibrada"].values
    df["umbral"] = oof["umbral_audio_demo"].values
    df["pred"] = (df["p"] >= df["umbral"]).astype(int)
    df["outcome"] = np.select(
        [
            (df["y"] == 1) & (df["pred"] == 1),
            (df["y"] == 0) & (df["pred"] == 0),
            (df["y"] == 0) & (df["pred"] == 1),
            (df["y"] == 1) & (df["pred"] == 0),
        ],
        ["TP", "TN", "FP", "FN"],
    )
    df["age_years"] = pd.to_numeric(df["age_raw"], errors="coerce")
    df["age_group"] = pd.cut(
        df["age_years"], bins=[-1, 2, 6, 100], labels=["<2 años", "2-5 años", ">=6 años"]
    )
    df["sexo"] = df["sex_raw"].astype(str).map({"0": "M", "1": "F"})
    df["duracion_s"] = (
        pd.to_numeric(df["event_end_ms"]) - pd.to_numeric(df["event_start_ms"])
    ) / 1000
    df["duracion_cuartil"] = pd.qcut(
        df["duracion_s"], 4, labels=["Q1 corta", "Q2", "Q3", "Q4 larga"]
    )

    patients = pd.read_csv(
        ROOT / "data/raw/SPRSound/Patient Summary/SPRSound_patient_summary.csv",
        dtype={"patient_num": str},
    ).rename(columns={"patient_num": "patient_id"})
    df = df.merge(patients[["patient_id", "disease"]], on="patient_id", how="left")

    counts = df["outcome"].value_counts().to_dict()
    tables = {}
    for column in [
        "event_label",
        "age_group",
        "sexo",
        "location_raw",
        "disease",
        "record_label",
        "duracion_cuartil",
        "split_official",
        "fold",
    ]:
        table = group_table(df, column)
        tables[column] = table
        table.to_csv(REPORTS / f"errores_por_{column}.csv", index=False)

    # Concentración por paciente
    patient_errors = (
        df.groupby("patient_id")
        .agg(
            eventos=("y", "size"),
            positivos=("y", "sum"),
            fp=("outcome", lambda s: (s == "FP").sum()),
            fn=("outcome", lambda s: (s == "FN").sum()),
            tp=("outcome", lambda s: (s == "TP").sum()),
        )
        .reset_index()
    )
    patient_errors["errores"] = patient_errors["fp"] + patient_errors["fn"]
    patient_errors = patient_errors.sort_values("errores", ascending=False)
    total_fp, total_fn = counts.get("FP", 0), counts.get("FN", 0)
    top10_fp_share = patient_errors.nlargest(10, "fp")["fp"].sum() / max(total_fp, 1) * 100
    top10_fn_share = patient_errors.nlargest(10, "fn")["fn"].sum() / max(total_fn, 1) * 100
    patients_with_wheeze = patient_errors[patient_errors["positivos"] > 0]
    all_missed = int(((patients_with_wheeze["tp"] == 0)).sum())
    any_fn = int((patients_with_wheeze["fn"] > 0).sum())

    # Agregación por grabación: cualquier sibilancia en la grabación
    recordings = (
        df.groupby(["patient_id", "recording_id"])
        .agg(y=("y", "max"), p_max=("p", "max"), p_media=("p", "mean"), eventos=("y", "size"))
        .reset_index()
    )
    rec_metrics = {}
    for col in ["p_max", "p_media"]:
        rec_metrics[col] = {
            "pr_auc": round(average_precision(recordings["y"].values, recordings[col].values), 4),
            "roc_auc": round(roc_auc(recordings["y"].values, recordings[col].values), 4),
        }

    # Cercanía al umbral
    errors = df[df["outcome"].isin(["FP", "FN"])].copy()
    errors["distancia_umbral"] = (errors["p"] - errors["umbral"]).abs()
    near = float((errors["distancia_umbral"] < 0.05).mean() * 100)
    fn_p = df[df["outcome"] == "FN"]["p"]
    fp_p = df[df["outcome"] == "FP"]["p"]

    # Ejemplos para escucha y espectrogramas
    wav_by_stem = {p.stem: p for p in (ROOT / "data/raw/wav").rglob("*.wav")}
    examples = pd.concat(
        [
            df[df["outcome"] == "FP"].nlargest(6, "p"),
            df[df["outcome"] == "FN"].nsmallest(6, "p"),
        ]
    ).reset_index(drop=True)
    example_rows = []
    fig, axes = plt.subplots(3, 4, figsize=(14, 8))
    for ax, (_, row) in zip(axes.ravel(), examples.iterrows()):
        sr, audio = read_wav_pcm16(wav_by_stem[row["recording_id"]])
        start = max(0, int(float(row["event_start_ms"]) / 1000 * sr) - sr // 4)
        end = min(len(audio), int(float(row["event_end_ms"]) / 1000 * sr) + sr // 4)
        segment = audio[start:end]
        rank = len(example_rows) + 1
        filename = f"{row['outcome'].lower()}_{rank:02d}.wav"
        write_wav(ERROR_DIR / filename, segment, sr)
        spec = spectrogram(segment, sr)
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(
            f"{row['outcome']} p={row['p']:.2f} {row['event_label']}\n"
            f"{row['age_years']:.1f} años, {row['disease']}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        example_rows.append(
            {
                "archivo": filename,
                "tipo": row["outcome"],
                "probabilidad": round(float(row["p"]), 4),
                "etiqueta": row["event_label"],
                "edad": row["age_years"],
                "sexo": row["sexo"],
                "localizacion": row["location_raw"],
                "enfermedad": row["disease"],
                "duracion_s": round(float(row["duracion_s"]), 3),
            }
        )
    plt.tight_layout()
    plt.savefig(REPORTS / "errores_espectrogramas.png", dpi=150)
    plt.close()
    pd.DataFrame(example_rows).to_csv(ERROR_DIR / "ejemplos.csv", index=False)
    df.drop(columns=["patient_id"]).to_csv(PROCESSED / "oof_errores_sin_id.csv", index=False)

    # Figura tasas FP/FN por etiqueta y edad
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    label_table = tables["event_label"].set_index("event_label")
    axes[0].bar(label_table.index, label_table["fp_pct_negativos"].fillna(0), label="FP % negativos")
    axes[0].bar(
        label_table.index,
        label_table["fn_pct_positivos"].fillna(0),
        alpha=0.7,
        label="FN % positivos",
    )
    axes[0].set_ylabel("%")
    axes[0].set_title("Error por etiqueta de evento")
    axes[0].tick_params(axis="x", rotation=35)
    age_table = tables["age_group"].set_index("age_group")
    x = np.arange(len(age_table))
    axes[1].bar(x - 0.2, age_table["fp_pct_negativos"], width=0.4, label="FP % negativos")
    axes[1].bar(x + 0.2, age_table["fn_pct_positivos"], width=0.4, label="FN % positivos")
    axes[1].set_xticks(x, age_table.index)
    axes[1].set_ylabel("%")
    axes[1].set_title("Error por edad")
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(REPORTS / "errores_tasas.png", dpi=160)
    plt.close()

    report = [
        "# Análisis de errores del modelo basal",
        "",
        "Predicciones OOF de la validación cruzada agrupada 5-fold, modelo audio+demografía, umbral por fold fijado en validación interna para especificidad 90 %.",
        "",
        f"- TP {counts.get('TP',0)}, TN {counts.get('TN',0)}, FP {total_fp}, FN {total_fn}.",
        f"- Sensibilidad {counts.get('TP',0)/(counts.get('TP',0)+total_fn)*100:.1f} %, especificidad {counts.get('TN',0)/(counts.get('TN',0)+total_fp)*100:.1f} %.",
        f"- El {near:.1f} % de los errores está a menos de 0,05 del umbral.",
        f"- Probabilidad mediana en FN {fn_p.median():.3f}; en FP {fp_p.median():.3f}.",
        "",
        "## Por etiqueta de evento",
        "",
        md(tables["event_label"]),
        "",
        "## Por edad",
        "",
        md(tables["age_group"]),
        "",
        "## Por enfermedad registrada",
        "",
        md(tables["disease"]),
        "",
        "## Por localización de auscultación",
        "",
        md(tables["location_raw"]),
        "",
        "## Por duración del evento",
        "",
        md(tables["duracion_cuartil"]),
        "",
        "## Concentración por paciente",
        "",
        f"- Los 10 pacientes con más FP concentran el {top10_fp_share:.1f} % de todos los FP.",
        f"- Los 10 pacientes con más FN concentran el {top10_fn_share:.1f} % de todos los FN.",
        f"- De {len(patients_with_wheeze)} pacientes con alguna sibilancia anotada, {any_fn} tienen al menos un FN y {all_missed} no tienen ningún TP al umbral elegido.",
        "",
        "## Agregación por grabación",
        "",
        f"- Grabaciones con eventos anotados: {len(recordings)}; con alguna sibilancia: {int(recordings['y'].sum())} ({recordings['y'].mean()*100:.1f} %).",
        f"- Probabilidad máxima del evento: PR-AUC {rec_metrics['p_max']['pr_auc']}, ROC-AUC {rec_metrics['p_max']['roc_auc']}.",
        f"- Probabilidad media: PR-AUC {rec_metrics['p_media']['pr_auc']}, ROC-AUC {rec_metrics['p_media']['roc_auc']}.",
        "",
        "## Ejemplos para revisión clínica",
        "",
        "En `reports/errores/` hay 6 FP de mayor probabilidad y 6 FN de menor probabilidad, con 0,25 s de contexto a cada lado, y `ejemplos.csv` con edad, etiqueta y enfermedad. La figura `errores_espectrogramas.png` los resume.",
    ]
    (REPORTS / "errores.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:12]))
    print(tables["event_label"].to_string(index=False))
    print(tables["age_group"].to_string(index=False))
    print(tables["disease"].to_string(index=False))
    print("grabaciones", rec_metrics)


if __name__ == "__main__":
    main()
