"""Frame-level importance estimation — zero-training, audio-feature based.

Combines two signals:
  1. Structural importance: RVQ layer index (lower = more important)
  2. Content importance: transient / onset detection via audio features

Returns per-frame importance score and adaptive K (how many layers to protect).
"""

import numpy as np
import torch


def compute_frame_importance(
    wav: np.ndarray,
    sr: int,
    frame_rate: float,
    hop_length: int | None = None,
) -> np.ndarray:
    """Compute per-frame importance score in [0, 1].

    High = transient/onset (hard to conceal) → protect more layers.
    Low  = steady-state or silence → PLC works fine, protect fewer layers.

    Args:
        wav: mono waveform, shape (T,)
        sr: sample rate
        frame_rate: codec frame rate (frames/sec)
        hop_length: analysis hop in samples; defaults to codec frame hop

    Returns:
        importance: (N,) float array in [0, 1]
    """
    if hop_length is None:
        hop_length = int(sr / frame_rate)

    n_frames = int(np.ceil(len(wav) / hop_length))
    importance = np.zeros(n_frames, dtype=np.float32)

    for i in range(n_frames):
        start = i * hop_length
        end = min(start + hop_length, len(wav))
        frame = wav[start:end].astype(np.float64)
        if len(frame) == 0:
            continue

        rms = np.sqrt(np.mean(frame ** 2)) + 1e-10
        zcr = np.mean(np.abs(np.diff(np.sign(frame)))) / 2.0

        # Spectral flux via short-time magnitude spectrum
        n_fft = min(512, len(frame))
        spec = np.abs(np.fft.rfft(frame, n=n_fft))
        if i > 0:
            prev_start = (i - 1) * hop_length
            prev_end = min(prev_start + hop_length, len(wav))
            prev_frame = wav[prev_start:prev_end].astype(np.float64)
            prev_spec = np.abs(np.fft.rfft(prev_frame, n=n_fft))
            flux = np.sqrt(np.mean((spec - prev_spec) ** 2))
        else:
            flux = 0.0

        # Energy delta
        if i > 0:
            prev_rms = np.sqrt(
                np.mean(wav[max(0, (i-1)*hop_length) : start].astype(np.float64) ** 2)
            ) + 1e-10
            delta_e = abs(rms - prev_rms) / max(rms, prev_rms)
        else:
            delta_e = 0.0

        importance[i] = _combine_features(rms, flux, delta_e, zcr)

    return importance


def _combine_features(
    rms: float, flux: float, delta_e: float, zcr: float
) -> float:
    """Map audio features to a 0–1 importance score.

    Rules:
      - silence (rms < threshold) → low importance (PLC doesn't matter)
      - transient (flux or delta_e high) → high importance (PLC hurts here)
      - steady voiced (low flux, low delta_e) → medium-low importance
    """
    silence_threshold = 0.005
    if rms < silence_threshold:
        return 0.1

    # Normalize flux and delta_e to roughly [0, 1]
    flux_norm = min(flux / 0.5, 1.0)
    delta_e_norm = min(delta_e / 0.5, 1.0)

    transient_score = max(flux_norm, delta_e_norm)

    # Blend: mostly transient-driven, slight zcr boost for fricatives
    score = 0.3 + 0.6 * transient_score + 0.1 * min(zcr, 1.0)
    return float(np.clip(score, 0.0, 1.0))


def importance_to_K(
    importance: np.ndarray,
    K_min: int = 2,
    K_max: int = 4,
    threshold: float = 0.6,
) -> np.ndarray:
    """Convert importance scores to per-frame K (layers to protect via piggyback).

    Args:
        importance: (N,) float array in [0, 1]
        K_min: layers to protect for low-importance frames
        K_max: layers to protect for high-importance frames
        threshold: importance threshold for switching K

    Returns:
        K_per_frame: (N,) int array, values in {K_min, K_max}
    """
    K_per_frame = np.where(importance >= threshold, K_max, K_min)
    return K_per_frame.astype(np.int32)
