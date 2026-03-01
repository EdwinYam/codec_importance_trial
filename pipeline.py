"""Full pipeline: encode → packetize → channel → receive → decode → metrics.

Implements the 4 experimental conditions:
  1. Baseline:   no piggyback, no PLC (missing tokens → 0)
  2. PLC only:   no piggyback, token repetition PLC
  3. Piggy only: piggyback FEC, no PLC (missing layers → 0)
  4. Piggy+PLC:  piggyback FEC + token repetition PLC
"""

from dataclasses import dataclass
import numpy as np
import torch
import torchaudio

from codec_wrappers.base import CodecInterface
from packetizer import packetize
from channel import random_loss, burst_loss
from plc import reconstruct_tokens
from importance import compute_frame_importance, importance_to_K
from metrics import compute_all_metrics


@dataclass
class ExperimentConfig:
    codec_name: str = "mimi"
    K: int = 2                      # fixed piggyback layers (ignored if adaptive)
    adaptive_K: bool = False        # use content-based adaptive K
    K_min: int = 2
    K_max: int = 4
    enable_piggyback: bool = True
    enable_plc: bool = True
    sacrifice: bool = True          # True=fixed bitrate (EVS), False=variable bitrate
    loss_type: str = "random"       # "random" or "burst"
    drop_ratio: float = 0.1
    burst_len: int = 3
    seed: int = 42


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    metrics: dict
    stats: dict
    ref_audio: np.ndarray | None = None
    deg_audio: np.ndarray | None = None


def load_audio(path: str, target_sr: int) -> np.ndarray:
    """Load and resample audio to target sample rate."""
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0).numpy()


def run_pipeline(
    audio_path: str,
    codec: CodecInterface,
    config: ExperimentConfig,
) -> ExperimentResult:
    """Run the full experimental pipeline for one configuration.

    Steps:
      1. Load & resample audio
      2. Encode → RVQ tokens [K, N]
      3. Compute frame importance (optional)
      4. Packetize with piggyback
      5. Simulate channel loss
      6. Reconstruct tokens (piggyback recovery + PLC)
      7. Decode → reconstructed waveform
      8. Compute metrics (PESQ, STOI, SI-SDR)
    """
    ci = codec.info()

    # 1. Load audio
    ref_wav = load_audio(audio_path, ci.sample_rate)

    # 2. Encode
    wav_tensor = torch.from_numpy(ref_wav).float()
    codes = codec.encode(wav_tensor)  # [K, N]
    codes_np = codes.cpu().numpy()
    L, N = codes_np.shape

    # 3. Determine K per frame
    if config.adaptive_K:
        importance = compute_frame_importance(
            ref_wav, ci.sample_rate, ci.frame_rate
        )
        # Align importance length with codec frames
        if len(importance) > N:
            importance = importance[:N]
        elif len(importance) < N:
            importance = np.pad(importance, (0, N - len(importance)))
        K_arr = importance_to_K(importance, config.K_min, config.K_max)
    else:
        K_arr = np.full(N, config.K, dtype=np.int32)

    # 4. Packetize
    packets = packetize(
        codes_np, K_arr, ci.frame_duration_ms,
        enable_piggyback=config.enable_piggyback,
        sacrifice=config.sacrifice,
    )

    # 5. Channel simulation
    if config.loss_type == "random":
        lost_mask = random_loss(N, config.drop_ratio, config.seed)
    elif config.loss_type == "burst":
        lost_mask = burst_loss(N, config.burst_len, config.drop_ratio, config.seed)
    else:
        lost_mask = np.zeros(N, dtype=bool)

    # 6. Reconstruct tokens
    recon_codes, stats = reconstruct_tokens(
        packets, lost_mask, L, N,
        enable_piggyback=config.enable_piggyback,
        enable_token_plc=config.enable_plc,
    )

    # 7. Decode
    recon_tensor = torch.from_numpy(recon_codes).long()
    deg_wav_tensor = codec.decode(recon_tensor)
    deg_wav = deg_wav_tensor.cpu().numpy().flatten()

    # Align lengths
    min_len = min(len(ref_wav), len(deg_wav))
    ref_wav = ref_wav[:min_len]
    deg_wav = deg_wav[:min_len]

    # 8. Metrics
    try:
        quality = compute_all_metrics(ref_wav, deg_wav, ci.sample_rate)
    except Exception as e:
        quality = {"PESQ": float("nan"), "STOI": float("nan"), "SI-SDR": float("nan"), "error": str(e)}

    stats["loss_mask_sum"] = int(lost_mask.sum())
    stats["loss_mask_ratio"] = float(lost_mask.mean())
    stats["total_frames"] = N

    return ExperimentResult(
        config=config,
        metrics=quality,
        stats=stats,
        ref_audio=ref_wav,
        deg_audio=deg_wav,
    )
