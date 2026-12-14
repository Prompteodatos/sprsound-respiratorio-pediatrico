"""Particiones agrupadas y estratificadas por paciente."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from statistics import median


def _hash_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def patient_fold(patient_id: str, n_folds: int = 5, seed: int = 20261214) -> int:
    return int(_hash_key(str(patient_id), seed)[:8], 16) % n_folds


def assign_patient_splits(patient_ids, seed: int = 20261214) -> dict[str, str]:
    """Asignación determinista aproximada 70/15/15 por paciente."""
    result = {}
    for patient_id in sorted(set(map(str, patient_ids))):
        fold = patient_fold(patient_id, n_folds=20, seed=seed)
        if fold < 14:
            result[patient_id] = "train"
        elif fold < 17:
            result[patient_id] = "validation"
        else:
            result[patient_id] = "test"
    return result


def assign_stratified_patient_splits(rows, seed: int = 20261214) -> dict[str, str]:
    """70/15/15 por paciente, estratificado por edad y carga de sibilancias.

    La carga se categoriza como 0, 1-9 o >=10 eventos de sibilancias por
    paciente, porque unos pocos niños concentran muchos eventos positivos.
    """
    ages: dict[str, list[float]] = defaultdict(list)
    wheeze: dict[str, int] = defaultdict(int)
    patients: set[str] = set()
    for row in rows:
        patient_id = str(row["patient_id"])
        patients.add(patient_id)
        try:
            ages[patient_id].append(float(row["age_raw"]))
        except (TypeError, ValueError):
            pass
        if row.get("event_label") in {"Wheeze", "Wheeze+Crackle"}:
            wheeze[patient_id] += 1

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for patient_id in patients:
        age = median(ages[patient_id]) if ages[patient_id] else 4.8
        age_group = "<2" if age < 2 else "2-5" if age < 6 else ">=6"
        count = wheeze[patient_id]
        burden = "0" if count == 0 else "1-9" if count < 10 else ">=10"
        strata[(age_group, burden)].append(patient_id)

    result: dict[str, str] = {}
    fractions = [("train", 0.70), ("validation", 0.15), ("test", 0.15)]
    for stratum, members in sorted(strata.items()):
        ordered = sorted(members, key=lambda pid: _hash_key(pid, seed))
        n = len(ordered)
        quotas = [(name, n * frac) for name, frac in fractions]
        counts = {name: int(quota) for name, quota in quotas}
        remainder = n - sum(counts.values())
        for name, _ in sorted(quotas, key=lambda item: item[1] - int(item[1]), reverse=True):
            if remainder == 0:
                break
            counts[name] += 1
            remainder -= 1
        start = 0
        for name, _ in fractions:
            for patient_id in ordered[start : start + counts[name]]:
                result[patient_id] = name
            start += counts[name]
    return result
