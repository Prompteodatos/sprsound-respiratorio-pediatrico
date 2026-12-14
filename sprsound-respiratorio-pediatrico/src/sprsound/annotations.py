"""Lectura de anotaciones SPRSound en JSON.

El nombre de archivo codifica paciente, edad, sexo, localización y número de
grabación separados por guiones bajos. Las anotaciones contienen nivel de
grabación y eventos con inicio, fin y tipo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def parse_recording_name(path: Path) -> dict:
    parts = path.stem.split("_")
    if len(parts) < 5:
        return {
            "recording_id": path.stem,
            "patient_id": None,
            "age_raw": None,
            "sex_raw": None,
            "location_raw": None,
            "recording_number": None,
        }
    return {
        "recording_id": path.stem,
        "patient_id": parts[0],
        "age_raw": parts[1],
        "sex_raw": parts[2],
        "location_raw": parts[3],
        "recording_number": parts[4],
    }


def _event_rows(payload: dict) -> Iterable[dict]:
    events = payload.get("event_annotation") or payload.get("events") or []
    if isinstance(events, dict):
        events = [events]
    for event in events:
        if isinstance(event, dict):
            yield event


def load_annotation(path: Path, split: str) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    base = parse_recording_name(path)
    base["split_official"] = split
    base["record_label"] = payload.get("record_annotation")
    rows = []
    for event in _event_rows(payload):
        row = dict(base)
        row["event_start_ms"] = event.get("start")
        row["event_end_ms"] = event.get("end")
        row["event_label"] = event.get("type") or event.get("label")
        rows.append(row)
    if not rows:
        rows.append({**base, "event_start_ms": None, "event_end_ms": None, "event_label": None})
    return rows


def load_split(directory: Path, split: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(directory.rglob("*.json")):
        rows.extend(load_annotation(path, split))
    return rows
