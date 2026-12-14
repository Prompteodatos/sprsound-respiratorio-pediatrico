"""Construye la tabla maestra evento-paciente y un resumen de auditoría."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sprsound.annotations import load_split
from sprsound.splits import assign_stratified_patient_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Raíz BioCAS2022")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    rows = []
    rows.extend(load_split(args.root / "train2022_json", "train2022"))
    test_root = args.root / "test2022_json"
    for child in sorted(test_root.iterdir()) if test_root.exists() else []:
        if child.is_dir():
            rows.extend(load_split(child, child.name))

    patients = {row["patient_id"] for row in rows if row["patient_id"]}
    splits = assign_stratified_patient_splits(rows)
    for row in rows:
        row["split_patient"] = splits.get(str(row["patient_id"]))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"eventos={len(rows)} pacientes={len(patients)}")


if __name__ == "__main__":
    main()
