"""Audio quality metrics: PESQ, STOI, SI-SDR."""

import numpy as np


def compute_pesq(ref: np.ndarray, deg: np.ndarray, sr: int) -> float:
    """Compute PESQ (Perceptual Evaluation of Speech Quality).

    Returns wideband PESQ score (range roughly 1.0 to 4.5).
    """
    from pesq import pesq

    if sr not in (8000, 16000):
        ref_16k = _resample(ref, sr, 16000)
        deg_16k = _resample(deg, sr, 16000)
        sr = 16000
    else:
        ref_16k, deg_16k = ref, deg

    min_len = min(len(ref_16k), len(deg_16k))
    ref_16k = ref_16k[:min_len]
    deg_16k = deg_16k[:min_len]

    mode = "wb" if sr == 16000 else "nb"
    return pesq(sr, ref_16k, deg_16k, mode)


def compute_stoi(ref: np.ndarray, deg: np.ndarray, sr: int) -> float:
    """Compute STOI (Short-Time Objective Intelligibility), range [0, 1]."""
    from pystoi import stoi

    min_len = min(len(ref), len(deg))
    return stoi(ref[:min_len], deg[:min_len], sr, extended=False)


def compute_si_sdr(ref: np.ndarray, deg: np.ndarray) -> float:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (dB)."""
    ref = ref.astype(np.float64)
    deg = deg.astype(np.float64)
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]

    ref -= ref.mean()
    deg -= deg.mean()

    dot = np.dot(ref, deg)
    s_ref_sq = np.dot(ref, ref) + 1e-10
    s_target = (dot / s_ref_sq) * ref
    e_noise = deg - s_target
    si_sdr = 10 * np.log10(np.dot(s_target, s_target) / (np.dot(e_noise, e_noise) + 1e-10) + 1e-10)
    return float(si_sdr)


def compute_all_metrics(ref: np.ndarray, deg: np.ndarray, sr: int) -> dict:
    """Compute all metrics at once."""
    return {
        "PESQ": compute_pesq(ref, deg, sr),
        "STOI": compute_stoi(ref, deg, sr),
        "SI-SDR": compute_si_sdr(ref, deg),
    }


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple resampling using scipy."""
    from scipy.signal import resample

    n_samples = int(len(audio) * target_sr / orig_sr)
    return resample(audio, n_samples).astype(np.float32)
