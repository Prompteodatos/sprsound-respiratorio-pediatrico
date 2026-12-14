"""Descarga WAV BioCAS2022 desde GitHub sin ejecutar código externo."""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "wav"
API = "https://api.github.com/repos/SJTU-YONGFU-RESEARCH-GRP/SPRSound/git/trees/main?recursive=1"
RAW = "https://raw.githubusercontent.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound/main/"


def fetch(entry: dict) -> tuple[str, int, bool]:
    rel = entry["path"]
    out = DEST / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == entry["size"]:
        return rel, entry["size"], True
    url = RAW + urllib.parse.quote(rel)
    tmp = out.with_suffix(out.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as fh:
                while chunk := response.read(1024 * 256):
                    fh.write(chunk)
            last_error = None
            break
        except Exception as exc:  # reintento de red
            last_error = exc
            import time

            time.sleep(2**attempt)
    if last_error is not None:
        raise last_error
    if tmp.stat().st_size != entry["size"]:
        raise RuntimeError(f"Tamaño inesperado en {rel}: {tmp.stat().st_size} != {entry['size']}")
    tmp.replace(out)
    return rel, entry["size"], False


def main() -> None:
    with urllib.request.urlopen(API, timeout=60) as response:
        tree = json.load(response)["tree"]
    entries = [
        e
        for e in tree
        if e["type"] == "blob"
        and e["path"].startswith("BioCAS2022/")
        and e["path"].lower().endswith(".wav")
    ]
    print(f"archivos={len(entries)} bytes={sum(e['size'] for e in entries)}", flush=True)
    done = 0
    cached = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, e) for e in entries]
        for future in as_completed(futures):
            _, _, was_cached = future.result()
            done += 1
            cached += int(was_cached)
            if done % 250 == 0 or done == len(entries):
                print(f"descargados {done}/{len(entries)} cache={cached}", flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "size", "sha"])
        writer.writeheader()
        for e in sorted(entries, key=lambda x: x["path"]):
            writer.writerow({"path": e["path"], "size": e["size"], "sha": e["sha"]})
    print("OK")


if __name__ == "__main__":
    main()
