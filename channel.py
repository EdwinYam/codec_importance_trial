"""Channel simulator — random i.i.d. loss and fixed-burst loss.

Produces a boolean loss mask: True = packet lost.
"""

import numpy as np


def random_loss(n_packets: int, drop_ratio: float, seed: int = 42) -> np.ndarray:
    """Independent identically distributed packet loss.

    Args:
        n_packets: total number of packets
        drop_ratio: probability of losing each packet (0..1)
        seed: random seed

    Returns:
        lost: (n_packets,) bool array, True = lost
    """
    rng = np.random.default_rng(seed)
    return rng.random(n_packets) < drop_ratio


def burst_loss(
    n_packets: int,
    burst_len: int,
    avg_drop_ratio: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Fixed-length burst loss: random burst start positions.

    Bursts of exactly `burst_len` consecutive lost packets are placed
    at random positions, with total loss rate ≈ avg_drop_ratio.

    Args:
        n_packets: total number of packets
        burst_len: consecutive packets lost per burst event
        avg_drop_ratio: target average loss ratio
        seed: random seed

    Returns:
        lost: (n_packets,) bool array
    """
    rng = np.random.default_rng(seed)
    lost = np.zeros(n_packets, dtype=bool)

    n_bursts = max(1, int(n_packets * avg_drop_ratio / burst_len))

    starts = rng.choice(max(1, n_packets - burst_len), size=n_bursts, replace=False)
    for s in starts:
        lost[s : s + burst_len] = True

    return lost


def gilbert_elliott(
    n_packets: int,
    p_good_to_bad: float = 0.02,
    p_bad_to_good: float = 0.3,
    loss_prob_good: float = 0.0,
    loss_prob_bad: float = 0.8,
    seed: int = 42,
) -> np.ndarray:
    """Gilbert-Elliott two-state Markov channel model.

    Args:
        n_packets: total packets
        p_good_to_bad: transition probability Good → Bad
        p_bad_to_good: transition probability Bad → Good
        loss_prob_good: loss probability in Good state
        loss_prob_bad: loss probability in Bad state
        seed: random seed

    Returns:
        lost: (n_packets,) bool array
    """
    rng = np.random.default_rng(seed)
    lost = np.zeros(n_packets, dtype=bool)
    in_bad = False

    for i in range(n_packets):
        if in_bad:
            lost[i] = rng.random() < loss_prob_bad
            if rng.random() < p_bad_to_good:
                in_bad = False
        else:
            lost[i] = rng.random() < loss_prob_good
            if rng.random() < p_good_to_bad:
                in_bad = True

    return lost
