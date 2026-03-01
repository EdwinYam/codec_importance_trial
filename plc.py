"""Packet Loss Concealment — token-level + audio-level, no training required.

Two-layer PLC strategy:

Layer 1 (Token-PLC):
  - If piggyback is available for a lost frame → use the piggybacked base layers
  - Missing layers → repeat tokens from the last received frame

Layer 2 (Audio-PLC):
  - If no tokens are available at all (complete loss) → repeat + crossfade
    the last decoded audio segment
"""

import numpy as np
from packetizer import Packet


def reconstruct_tokens(
    packets: list[Packet],
    lost_mask: np.ndarray,
    total_layers: int,
    total_frames: int,
    enable_piggyback: bool = True,
    enable_token_plc: bool = True,
) -> tuple[np.ndarray, dict]:
    """Reconstruct the full [L, N] token matrix from received packets.

    Args:
        packets: list of Packet objects
        lost_mask: (N,) bool array, True = packet lost
        total_layers: L (total RVQ layers)
        total_frames: N (total number of frames)
        enable_piggyback: whether to use piggyback data from next packet
        enable_token_plc: whether to apply token repetition PLC

    Returns:
        codes: [L, N] int array — reconstructed tokens
        stats: dict with concealment statistics
    """
    codes = np.full((total_layers, total_frames), -1, dtype=np.int64)
    stats = {
        "frames_received": 0,
        "frames_piggy_recovered": 0,
        "frames_token_plc": 0,
        "frames_total_loss": 0,
        "layers_from_primary": 0,
        "layers_from_piggy": 0,
        "layers_from_plc": 0,
    }

    # Pass 1: fill in primary data from received packets
    for pkt in packets:
        t = pkt.seq
        if t >= total_frames:
            continue
        if not lost_mask[t]:
            s, e = pkt.primary_layers
            if pkt.primary_tokens is not None:
                codes[s:e, t] = pkt.primary_tokens[:, 0]
                stats["layers_from_primary"] += e - s
            stats["frames_received"] += 1

    # Pass 2: recover lost frames using piggyback from NEXT received packet
    if enable_piggyback:
        for pkt in packets:
            t = pkt.seq
            piggy_t = pkt.piggy_frame_seq
            if piggy_t < 0 or piggy_t >= total_frames:
                continue
            if not lost_mask[t] and lost_mask[piggy_t]:
                # This packet was received and carries piggy for a lost frame
                if pkt.piggy_tokens is not None:
                    s, e = pkt.piggy_layers
                    codes[s:e, piggy_t] = pkt.piggy_tokens[:, 0]
                    stats["frames_piggy_recovered"] += 1
                    stats["layers_from_piggy"] += e - s

    # Pass 3: token repetition PLC for remaining missing layers
    if enable_token_plc:
        for t in range(total_frames):
            missing = codes[:, t] == -1
            if not missing.any():
                continue

            # Find last available frame
            ref_t = _find_last_available(codes, t)
            if ref_t is not None:
                for layer in range(total_layers):
                    if codes[layer, t] == -1:
                        codes[layer, t] = codes[layer, ref_t]
                        stats["layers_from_plc"] += 1
                if lost_mask[t]:
                    stats["frames_token_plc"] += 1

    # Count frames with no data at all
    for t in range(total_frames):
        if (codes[:, t] == -1).all():
            stats["frames_total_loss"] += 1

    # Replace any remaining -1 with 0 (neutral index)
    codes = np.clip(codes, 0, None)

    return codes, stats


def _find_last_available(codes: np.ndarray, t: int) -> int | None:
    """Find the most recent frame before t that has at least partial data."""
    for prev in range(t - 1, -1, -1):
        if (codes[:, prev] != -1).any():
            return prev
    # Also check forward (for first frame edge case)
    L, N = codes.shape
    for nxt in range(t + 1, N):
        if (codes[:, nxt] != -1).any():
            return nxt
    return None


def audio_plc_crossfade(
    segments: list[np.ndarray | None],
    frame_samples: int,
    crossfade_samples: int = 64,
) -> np.ndarray:
    """Audio-level PLC: replace None segments with crossfaded repetition.

    Args:
        segments: list of audio segments (or None for lost frames)
        frame_samples: expected samples per frame
        crossfade_samples: overlap-add crossfade length

    Returns:
        output: concatenated audio
    """
    output_parts = []
    last_good = np.zeros(frame_samples, dtype=np.float32)

    for seg in segments:
        if seg is not None:
            chunk = seg.flatten()
            if len(chunk) > 0:
                last_good = chunk[-frame_samples:] if len(chunk) >= frame_samples else chunk
            output_parts.append(chunk)
        else:
            # Repeat last good segment with fade
            repeated = last_good.copy()
            cf = min(crossfade_samples, len(repeated) // 2)
            if cf > 0:
                fade = np.linspace(0.95, 0.85, cf, dtype=np.float32)
                repeated[:cf] *= fade
            output_parts.append(repeated)

    if output_parts:
        return np.concatenate(output_parts)
    return np.zeros(0, dtype=np.float32)
