"""PLC: Zero-Fill -- fill lost packets with zeros (silence)."""

from __future__ import annotations

from typing import List

import torch

from loss_sim.packetizer import Packet


def conceal_zero_fill(packets: List[Packet]) -> List[Packet]:
    """Replace lost packet tokens with zeros.

    This is the simplest concealment: lost segments become silence.

    Parameters
    ----------
    packets : list of Packet

    Returns
    -------
    packets : same list, lost packets filled with zeros
    """
    for pkt in packets:
        if pkt.lost and pkt.tokens is not None:
            if isinstance(pkt.tokens, torch.Tensor):
                pkt.tokens = torch.zeros_like(pkt.tokens)
                if pkt.codebook_indices is not None:
                    pkt.codebook_indices = torch.zeros_like(pkt.codebook_indices)
            elif isinstance(pkt.tokens, (bytes, bytearray)):
                # For byte-based codecs, set to None (decoder handles silence)
                pkt.tokens = None
            pkt.lost = False  # "concealed" with zeros

    return packets
