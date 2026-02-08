"""Random drop policy -- lost packets are simply removed (no prioritization)."""

from __future__ import annotations

from typing import List

import torch

from loss_sim.packetizer import Packet


def apply_random_drop(packets: List[Packet]) -> List[Packet]:
    """Apply random drop: packets flagged as ``lost`` get their tokens zeroed.

    This is the "dumb" baseline -- no codec-aware intelligence.
    Lost packets have their tokens replaced with zeros of the same shape.

    Parameters
    ----------
    packets : list of Packet with ``.lost`` already set by a loss model

    Returns
    -------
    packets : same list, tokens of lost packets replaced with zeros
    """
    for pkt in packets:
        if pkt.lost and pkt.tokens is not None:
            if isinstance(pkt.tokens, torch.Tensor):
                pkt.tokens = torch.zeros_like(pkt.tokens)
                if pkt.codebook_indices is not None:
                    pkt.codebook_indices = torch.zeros_like(pkt.codebook_indices)
            # For non-tensor types (e.g. Lyra bytes), set to None
            elif isinstance(pkt.tokens, (bytes, bytearray)):
                pkt.tokens = None
    return packets
