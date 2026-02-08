"""Gilbert-Elliott (two-state Markov) bursty packet loss model.

States:
  - **Good (G)**: low / zero loss probability
  - **Bad  (B)**: high loss probability *h*

Transition probabilities:
  - p = P(G → B)   "enter burst"
  - r = P(B → G)   "leave burst"

We parameterize by user-friendly quantities:
  - *avg_loss_rate*  (overall average)
  - *avg_burst_length* in packets

And derive (p, r, h) so that:
  - E[burst_length] = 1/r = avg_burst_length
  - Steady-state loss rate = p*h / (p + r)   ≈ avg_loss_rate

With the simplification h = 1 (all packets in Bad state are lost):
  - r = 1 / avg_burst_length
  - p = avg_loss_rate * r / (1 - avg_loss_rate)

Reference: ITU-T G.1050, RFC 3611 (RTCP-XR burstiness metrics).
"""

from __future__ import annotations

import random
from typing import List

from loss_sim.packetizer import Packet


def _derive_params(avg_loss_rate: float, avg_burst_length: float) -> dict:
    """Derive Gilbert-Elliott parameters from user-friendly config values.

    Returns dict with keys: p, r, h, avg_loss_rate, avg_burst_length.
    """
    h = 1.0  # loss probability in Bad state
    r = 1.0 / avg_burst_length                        # P(B→G)
    # p = avg_loss_rate * r / (h - avg_loss_rate * h + avg_loss_rate * ... )
    # With h=1: steady_loss = p / (p + r)
    # So p = avg_loss_rate * r / (1 - avg_loss_rate)
    if avg_loss_rate >= 1.0:
        p = 1.0
    elif avg_loss_rate <= 0.0:
        p = 0.0
    else:
        p = avg_loss_rate * r / (1.0 - avg_loss_rate)

    # Clamp to valid probabilities
    p = min(max(p, 0.0), 1.0)
    r = min(max(r, 0.0), 1.0)

    return {
        "p": p,
        "r": r,
        "h": h,
        "avg_loss_rate": avg_loss_rate,
        "avg_burst_length": avg_burst_length,
    }


def apply_gilbert_elliott_loss(
    packets: List[Packet],
    avg_loss_rate: float,
    avg_burst_length: float,
    seed: int | None = None,
) -> List[Packet]:
    """Mark packets as lost using the Gilbert-Elliott model.

    Parameters
    ----------
    packets : list of Packet objects (modified in-place)
    avg_loss_rate : target average loss probability
    avg_burst_length : average number of consecutive lost packets
    seed : random seed for reproducibility

    Returns
    -------
    packets : same list with ``.lost`` flags updated
    """
    params = _derive_params(avg_loss_rate, avg_burst_length)
    mask = generate_ge_loss_mask(
        n_packets=len(packets),
        p=params["p"],
        r=params["r"],
        h=params["h"],
        seed=seed,
    )
    for pkt, lost in zip(packets, mask):
        pkt.lost = lost
    return packets


def generate_ge_loss_mask(
    n_packets: int,
    p: float,
    r: float,
    h: float = 1.0,
    seed: int | None = None,
) -> List[bool]:
    """Generate a loss mask from the Gilbert-Elliott Markov chain.

    Parameters
    ----------
    n_packets : number of packets
    p : P(Good → Bad)
    r : P(Bad → Good)
    h : loss probability in Bad state (default 1.0)
    seed : random seed

    Returns
    -------
    mask : list of bool (True = lost)
    """
    rng = random.Random(seed)

    # Start in Good state with probability proportional to steady-state
    state_good = True  # start in Good state
    mask: List[bool] = []

    for _ in range(n_packets):
        if state_good:
            lost = False  # Good state: no loss (or very low)
        else:
            lost = rng.random() < h  # Bad state: lose with prob h

        mask.append(lost)

        # State transition
        if state_good:
            if rng.random() < p:
                state_good = False  # G → B
        else:
            if rng.random() < r:
                state_good = True   # B → G

    return mask


def get_ge_param_grid(
    avg_loss_rates: List[float],
    avg_burst_lengths: List[float],
) -> List[dict]:
    """Build parameter grid for Gilbert-Elliott experiments.

    Returns
    -------
    list of dicts like ``{"avg_loss_rate": 0.05, "avg_burst_length": 4, "type": "gilbert_elliott", ...}``
    """
    grid: List[dict] = []
    for lr in avg_loss_rates:
        for bl in avg_burst_lengths:
            params = _derive_params(lr, bl)
            params["type"] = "gilbert_elliott"
            grid.append(params)
    return grid
