"""PLC: Token Interpolation -- fill lost packets by interpolating neighbors."""

from __future__ import annotations

from typing import List, Optional

import torch

from loss_sim.packetizer import Packet


def conceal_token_interp(packets: List[Packet]) -> List[Packet]:
    """Interpolate lost packet tokens from the nearest good neighbors.

    For each lost packet, find the closest preceding and following good
    packets and linearly interpolate their tokens.

    If only one neighbor exists, it falls back to repeating that neighbor.

    Parameters
    ----------
    packets : list of Packet

    Returns
    -------
    packets : same list, lost packets filled with interpolated tokens
    """
    n = len(packets)

    for i in range(n):
        pkt = packets[i]
        if not pkt.lost:
            continue
        if pkt.tokens is None:
            continue

        # Find nearest good predecessor
        prev_tokens = _find_neighbor(packets, i, direction=-1)
        # Find nearest good successor
        next_tokens = _find_neighbor(packets, i, direction=+1)

        if prev_tokens is not None and next_tokens is not None:
            # Linear interpolation
            if isinstance(prev_tokens, torch.Tensor) and isinstance(next_tokens, torch.Tensor):
                # Interpolation weight based on position
                prev_idx = _find_neighbor_idx(packets, i, -1)
                next_idx = _find_neighbor_idx(packets, i, +1)
                span = next_idx - prev_idx
                alpha = (i - prev_idx) / span if span > 0 else 0.5
                # For integer codes, interpolate in float then round
                interp = (1 - alpha) * prev_tokens.float() + alpha * next_tokens.float()
                pkt.tokens = interp.to(prev_tokens.dtype)
                if pkt.codebook_indices is not None:
                    pkt.codebook_indices = pkt.tokens.clone()
            else:
                pkt.tokens = prev_tokens  # fallback: repeat previous
        elif prev_tokens is not None:
            if isinstance(prev_tokens, torch.Tensor):
                pkt.tokens = prev_tokens.clone()
            else:
                pkt.tokens = prev_tokens
        elif next_tokens is not None:
            if isinstance(next_tokens, torch.Tensor):
                pkt.tokens = next_tokens.clone()
            else:
                pkt.tokens = next_tokens
        # else: keep zeros / None

        pkt.lost = False  # mark as concealed

    return packets


def _find_neighbor(
    packets: List[Packet],
    idx: int,
    direction: int,
) -> Optional[torch.Tensor]:
    """Find the nearest non-lost packet's tokens in the given direction."""
    i = idx + direction
    while 0 <= i < len(packets):
        if not packets[i].lost and packets[i].tokens is not None:
            t = packets[i].tokens
            if isinstance(t, torch.Tensor):
                return t.clone()
            return t
        i += direction
    return None


def _find_neighbor_idx(
    packets: List[Packet],
    idx: int,
    direction: int,
) -> int:
    """Find the index of the nearest non-lost packet."""
    i = idx + direction
    while 0 <= i < len(packets):
        if not packets[i].lost and packets[i].tokens is not None:
            return i
        i += direction
    return idx  # fallback
