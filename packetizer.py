"""RTP-like packetizer with EVS-style piggyback FEC.

Supports two modes:

1. Fixed bitrate (sacrifice=True, EVS style):
   - primary: layers 1..(L-K) of frame t
   - piggyback: layers 1..K of frame t-1
   - Total tokens per packet = L (constant)

2. Variable bitrate (sacrifice=False):
   - primary: ALL L layers of frame t
   - piggyback: layers 1..K of frame t-1
   - Total tokens per packet = L + K (extra bandwidth)
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Packet:
    seq: int
    timestamp_ms: float
    primary_tokens: np.ndarray | None
    piggy_tokens: np.ndarray | None
    primary_layers: tuple[int, int] = (0, 0)
    piggy_layers: tuple[int, int] = (0, 0)
    piggy_frame_seq: int = -1


def packetize(
    codes: np.ndarray,
    K: int | np.ndarray,
    frame_duration_ms: float,
    enable_piggyback: bool = True,
    sacrifice: bool = True,
) -> list[Packet]:
    """Pack RVQ tokens into RTP-like packets with optional piggyback.

    Args:
        codes: [L, N] int array — L layers, N frames
        K: int or [N] int array — layers to protect per frame
        frame_duration_ms: duration of each codec frame
        enable_piggyback: whether to include piggyback FEC
        sacrifice: if True, drop last K layers from primary (fixed bitrate);
                   if False, keep all layers in primary (variable bitrate)

    Returns:
        packets: list of Packet, one per frame
    """
    L, N = codes.shape

    if isinstance(K, (int, np.integer)):
        K_arr = np.full(N, K, dtype=np.int32)
    else:
        K_arr = np.asarray(K, dtype=np.int32)
        assert len(K_arr) == N

    packets = []
    for t in range(N):
        k = int(K_arr[t])
        k = min(k, L - 1)

        if enable_piggyback:
            if sacrifice:
                primary = codes[:L - k, t:t+1]
                primary_layers = (0, L - k)
            else:
                primary = codes[:, t:t+1]
                primary_layers = (0, L)

            if t > 0:
                piggy = codes[:k, t-1:t]
                piggy_layers = (0, k)
                piggy_seq = t - 1
            else:
                piggy = None
                piggy_layers = (0, 0)
                piggy_seq = -1
        else:
            primary = codes[:, t:t+1]
            primary_layers = (0, L)
            piggy = None
            piggy_layers = (0, 0)
            piggy_seq = -1

        pkt = Packet(
            seq=t,
            timestamp_ms=t * frame_duration_ms,
            primary_tokens=primary,
            piggy_tokens=piggy,
            primary_layers=primary_layers,
            piggy_layers=piggy_layers,
            piggy_frame_seq=piggy_seq,
        )
        packets.append(pkt)

    return packets
