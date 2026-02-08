"""i.i.d. (Bernoulli) random packet loss model.

Each packet is independently dropped with probability *loss_rate*.
"""

from __future__ import annotations

import random
from typing import List

from loss_sim.packetizer import Packet


def apply_iid_loss(
    packets: List[Packet],
    loss_rate: float,
    seed: int | None = None,
) -> List[Packet]:
    """Mark packets as lost using i.i.d. Bernoulli sampling.

    Parameters
    ----------
    packets : list of Packet objects (modified in-place)
    loss_rate : probability of losing each packet (0.0 to 1.0)
    seed : random seed for reproducibility

    Returns
    -------
    packets : same list with ``.lost`` flags updated
    """
    rng = random.Random(seed)
    for pkt in packets:
        pkt.lost = rng.random() < loss_rate
    return packets


def generate_iid_loss_mask(
    n_packets: int,
    loss_rate: float,
    seed: int | None = None,
) -> List[bool]:
    """Generate a boolean loss mask (True = lost).

    Returns
    -------
    mask : list of bool, length *n_packets*
    """
    rng = random.Random(seed)
    return [rng.random() < loss_rate for _ in range(n_packets)]


def get_iid_param_grid(config_loss_rates: List[float]) -> List[dict]:
    """Build parameter grid from config.

    Returns
    -------
    list of dicts like ``{"loss_rate": 0.05, "type": "iid"}``
    """
    return [{"loss_rate": lr, "type": "iid"} for lr in config_loss_rates]
