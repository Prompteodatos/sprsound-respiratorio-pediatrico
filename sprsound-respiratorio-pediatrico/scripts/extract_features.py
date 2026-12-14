"""Extrae MFCC y rasgos espectrales por evento anotado.

Implementación propia con NumPy/SciPy; no ejecuta código del repositorio externo.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fftpack import dct
import struct

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data" / "processed" / "events.json"
WAV_ROOT = ROOT / "data" / "raw" / "wav"
OUT = ROOT / "data" / "processed"


def read_wav_pcm16(path: Path) -> tuple[int, np.ndarray]:
    """Lee PCM16 ignorando nBlockAlign, incorrecto en SPRSound (4 en mono)."""
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"No es WAV RIFF: {path.name}")
    offset = 12
    sr = None
    channels = None
    bits = None
    audio = None
    while offset + 8 <= len(raw):
        chunk_id = raw[offset : offset + 4]
        size = struct.unpack("<I", raw[offset + 4 : offset + 8])[0]
        payload = raw[offset + 8 : offset + 8 + size]
        if chunk_id == b"fmt ":
            _, channels, sr, _, _, bits = struct.unpack("<HHIIHH", payload[:16])
        elif chunk_id == b"data":
            audio = np.frombuffer(payload, dtype="<i2").astype(np.float64) / 32768
            break
        offset += 8 + size + (size % 2)
    if sr is None or audio is None or bits != 16:
        raise ValueError(f"WAV no soportado: {path.name} sr={sr} bits={bits}")
    if channels and channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return int(sr), audio


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 26, fmin: float = 50) -> np.ndarray:
    fmax = sr / 2
    mel_points = np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        for j in range(left, center):
            if center > left:
                fb[i, j] = (j - left) / (center - left)
        for j in range(center, right):
            if right > center:
                fb[i, j] = (right - j) / (right - center)
    return fb


def delta(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return np.zeros_like(x)
    return np.gradient(x, axis=0)


def segment_features(audio: np.ndarray, sr: int) -> np.ndarray:
    frame_len = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    if len(audio) < frame_len:
        audio = np.pad(audio, (0, frame_len - len(audio)))
    n_frames = 1 + max(0, (len(audio) - frame_len) // hop)
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop, audio.strides[0]),
    ).copy()
    # Preénfasis y ventana
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames *= np.hamming(frame_len)
    n_fft = 1 << int(np.ceil(np.log2(frame_len)))
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (np.abs(spectrum) ** 2) / n_fft
    fb = mel_filterbank(sr, n_fft)
    mel_energy = power @ fb.T
    mel_energy = np.where(mel_energy == 0, np.finfo(float).eps, mel_energy)
    log_mel = np.log(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]
    feats = np.hstack([mfcc, delta(mfcc), delta(delta(mfcc))])

    freqs = np.fft.rfftfreq(n_fft, d=1 / sr)
    mag = np.abs(spectrum) + 1e-12
    centroid = (mag * freqs).sum(axis=1) / mag.sum(axis=1)
    bandwidth = np.sqrt((mag * (freqs - centroid[:, None]) ** 2).sum(axis=1) / mag.sum(axis=1))
    cumulative = np.cumsum(mag, axis=1)
    rolloff_idx = (cumulative >= 0.85 * cumulative[:, -1:]).argmax(axis=1)
    rolloff = freqs[rolloff_idx]
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    extra = np.column_stack([np.log(rms), centroid / sr, bandwidth / sr, rolloff / sr, zcr])
    all_feats = np.hstack([feats, extra])
    return np.concatenate([all_feats.mean(axis=0), all_feats.std(axis=0)])


def main() -> None:
    df = pd.DataFrame(json.loads(EVENTS.read_text(encoding="utf-8")))
    df = df[df["event_label"].notna()].reset_index(drop=True)
    wav_by_stem = {p.stem: p for p in WAV_ROOT.rglob("*.wav")}
    print(f"eventos={len(df)} wav={len(wav_by_stem)}")
    missing = sorted(set(df["recording_id"]) - set(wav_by_stem))
    if missing:
        raise RuntimeError(f"Faltan {len(missing)} grabaciones; ejemplo {missing[:3]}")

    features = []
    sample_rates = {}
    cache: dict[str, tuple[int, np.ndarray]] = {}
    for i, row in df.iterrows():
        rec = row["recording_id"]
        if rec not in cache:
            if len(cache) > 20:
                cache.clear()
            sr, audio = read_wav_pcm16(wav_by_stem[rec])
            cache[rec] = (sr, audio)
            sample_rates[sr] = sample_rates.get(sr, 0) + 1
        sr, audio = cache[rec]
        start = int(float(row["event_start_ms"]) / 1000 * sr)
        end = int(float(row["event_end_ms"]) / 1000 * sr)
        segment = audio[max(0, start) : max(start + 1, end)]
        features.append(segment_features(segment, sr))
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(df)}", flush=True)

    x = np.vstack(features).astype(np.float32)
    names = []
    base = [f"mfcc{i}" for i in range(13)] + [f"dmfcc{i}" for i in range(13)] + [f"ddmfcc{i}" for i in range(13)]
    base += ["log_rms", "centroid", "bandwidth", "rolloff", "zcr"]
    names = [f"{b}_mean" for b in base] + [f"{b}_std" for b in base]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features_mfcc.npz", X=x, feature_names=np.array(names))
    df.to_csv(OUT / "events_annotated.csv", index=False)
    print(f"OK X={x.shape} sample_rates={sample_rates}")


if __name__ == "__main__":
    main()
