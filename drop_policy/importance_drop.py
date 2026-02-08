"""Importance-aware drop policy -- keep the most important tokens when packets are lost.

Strategies (codec-dependent):
  - ``rvq_layers``:    drop higher-layer codebooks first (EnCodec, Mimi, DAC)
  - ``multi_stream``:  drop detail stream first (PAST, AudioDec)
  - ``single_stream``: protect anchor frames at regular intervals (FocalCodec, Lyra)
  - ``time_invariant``: keep time-invariant codes (TiCodec-style, future)
"""

from __future__ import annotations

import math
from typing import List

import torch

from loss_sim.packetizer import Packet


def apply_importance_drop(
    packets: List[Packet],
    importance_type: str,
    num_codebooks: int = 1,
    anchor_interval: int = 5,
    config_rules: dict | None = None,
) -> List[Packet]:
    """Apply importance-aware drop to packets.

    Parameters
    ----------
    packets : list of Packet with ``.lost`` already set
    importance_type : one of ``"rvq_layers"``, ``"multi_stream"``,
        ``"single_stream"``, ``"time_invariant"``
    num_codebooks : number of RVQ layers (used for rvq_layers strategy)
    anchor_interval : keep every N-th packet as anchor (for single_stream)
    config_rules : additional rules from YAML config

    Returns
    -------
    packets : modified in-place
    """
    config_rules = config_rules or {}

    if importance_type == "rvq_layers":
        return _drop_rvq_layers(packets, num_codebooks)
    elif importance_type == "multi_stream":
        return _drop_detail_stream(packets, num_codebooks)
    elif importance_type == "single_stream":
        return _drop_with_anchors(packets, anchor_interval)
    elif importance_type == "time_invariant":
        return _drop_time_variant_first(packets)
    else:
        # Fallback to random-like zeroing
        for pkt in packets:
            if pkt.lost and pkt.tokens is not None and isinstance(pkt.tokens, torch.Tensor):
                pkt.tokens = torch.zeros_like(pkt.tokens)
        return packets


def _drop_rvq_layers(packets: List[Packet], num_codebooks: int) -> List[Packet]:
    """For RVQ codecs: when a packet is lost, drop higher codebook layers
    first instead of losing everything.

    The idea: base layers carry coarse structure, enhancement layers carry
    fine detail. Under loss, gracefully degrade by keeping base layers
    from neighboring packets.

    Implementation: for lost packets, zero out all codebooks (full loss).
    For adjacent-to-loss packets, optionally keep only the first K codebooks
    to redistribute bandwidth.
    """
    for pkt in packets:
        if pkt.lost and pkt.tokens is not None and isinstance(pkt.tokens, torch.Tensor):
            # Full loss: zero everything
            pkt.tokens = torch.zeros_like(pkt.tokens)

    # Redistribute: for non-lost packets near a burst, we could
    # conceptually "save bandwidth" by dropping their top layers
    # to allow retransmission of base layers. This is a simplified version.
    # In practice, this would be done at the sender side.

    # Mark anchor codebooks: first half of codebooks are "important"
    important_cbs = max(1, num_codebooks // 2)
    for i, pkt in enumerate(packets):
        if pkt.lost:
            continue
        # Check if adjacent to a lost packet
        has_lost_neighbor = False
        if i > 0 and packets[i - 1].lost:
            has_lost_neighbor = True
        if i < len(packets) - 1 and packets[i + 1].lost:
            has_lost_neighbor = True

        if has_lost_neighbor and isinstance(pkt.tokens, torch.Tensor) and pkt.tokens.dim() >= 3:
            # Drop enhancement layers to "save bandwidth" for the lost neighbor
            pkt.tokens = pkt.tokens.clone()
            pkt.tokens[:, important_cbs:, :] = 0

    return packets


def _drop_detail_stream(packets: List[Packet], num_codebooks: int) -> List[Packet]:
    """For multi-stream codecs (PAST, AudioDec): drop detail stream first.

    Convention: first ``num_codebooks // 2`` streams are "base",
    remaining are "detail".
    """
    base_cbs = max(1, num_codebooks // 2)

    for pkt in packets:
        if pkt.lost and pkt.tokens is not None and isinstance(pkt.tokens, torch.Tensor):
            if pkt.tokens.dim() >= 3:
                # Keep base stream, zero out detail stream
                pkt.tokens = pkt.tokens.clone()
                pkt.tokens[:, base_cbs:, :] = 0
                pkt.lost = False  # partially recovered (base survived)
            else:
                pkt.tokens = torch.zeros_like(pkt.tokens)

    return packets


def _drop_with_anchors(
    packets: List[Packet],
    anchor_interval: int = 5,
) -> List[Packet]:
    """For single-stream codecs: protect anchor frames (every N-th packet).

    Instead of losing all marked packets, "upgrade" anchor frames to
    non-lost status (as if they were sent with higher priority / FEC).
    """
    for i, pkt in enumerate(packets):
        # Mark anchors
        if i % anchor_interval == 0:
            pkt.is_anchor = True

    for pkt in packets:
        if pkt.lost:
            if pkt.is_anchor:
                # Anchor protected: not lost
                pkt.lost = False
            else:
                # Non-anchor: full loss
                if pkt.tokens is not None and isinstance(pkt.tokens, torch.Tensor):
                    pkt.tokens = torch.zeros_like(pkt.tokens)
                elif isinstance(pkt.tokens, (bytes, bytearray)):
                    pkt.tokens = None

    return packets


def _drop_time_variant_first(packets: List[Packet]) -> List[Packet]:
    """For codecs with time-invariant codes: keep time-invariant, drop
    time-variant codes first.

    This is a placeholder for TiCodec-style codecs where some tokens
    represent global speaker/style info (time-invariant) and others
    represent frame-level content (time-variant).

    Current implementation: treat first frame's tokens as "time-invariant"
    and protect them; all other lost frames get zeroed.
    """
    first_protected = False
    for pkt in packets:
        if pkt.lost:
            if not first_protected:
                # Protect the first occurrence
                pkt.lost = False
                first_protected = True
            else:
                if pkt.tokens is not None and isinstance(pkt.tokens, torch.Tensor):
                    pkt.tokens = torch.zeros_like(pkt.tokens)
    return packets
