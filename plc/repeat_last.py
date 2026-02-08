"""PLC: Repeat-Last -- fill lost packets by repeating the last good packet."""

from __future__ import annotations

from typing import List

import torch

from loss_sim.packetizer import Packet


def conceal_repeat_last(packets: List[Packet]) -> List[Packet]:
    """For each lost packet, replace its tokens with the last known good packet.

    Parameters
    ----------
    packets : list of Packet (tokens of lost packets may be zeroed or None)

    Returns
    -------
    packets : same list, lost packets now carry repeated tokens
    """
    last_good_tokens = None
    last_good_cb = None

    for pkt in packets:
        if not pkt.lost and pkt.tokens is not None:
            # Remember the last good packet
            if isinstance(pkt.tokens, torch.Tensor):
                last_good_tokens = pkt.tokens.clone()
                last_good_cb = pkt.codebook_indices.clone() if pkt.codebook_indices is not None else None
            else:
                last_good_tokens = pkt.tokens  # bytes etc.
                last_good_cb = pkt.codebook_indices
        elif pkt.lost and last_good_tokens is not None:
            # Repeat last good
            if isinstance(last_good_tokens, torch.Tensor):
                # Match shape if needed (e.g. if packet sizes differ)
                target_shape = pkt.tokens.shape if (isinstance(pkt.tokens, torch.Tensor) and pkt.tokens is not None) else last_good_tokens.shape
                pkt.tokens = last_good_tokens.clone()
                if last_good_cb is not None:
                    pkt.codebook_indices = last_good_cb.clone()
            else:
                pkt.tokens = last_good_tokens
                pkt.codebook_indices = last_good_cb
            # Mark as concealed (not truly lost anymore in terms of data)
            pkt.lost = False

    return packets
