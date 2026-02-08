"""Packetizer -- group codec tokens into packets.

Two modes:
  - ``codec_frame``: each codec frame = one packet
  - ``rtp_20ms``: tokens grouped into 20 ms payloads (RTP-like)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List

import torch


@dataclass
class Packet:
    """One logical packet of codec tokens."""
    seq: int                   # sequence number (0-indexed)
    time_ms: float             # start time of this packet in the audio
    tokens: Any                # tensor slice or list of tokens
    is_anchor: bool = False    # used by importance_drop anchor heuristic
    lost: bool = False         # will be set by loss models
    codebook_indices: Any = None  # per-codebook view (for RVQ importance drop)


def packetize_codec_frame(
    codes: torch.Tensor,
    frame_ms: float,
    num_codebooks: int = 1,
) -> List[Packet]:
    """One packet per codec frame.

    Parameters
    ----------
    codes : (B, n_codebooks, n_frames) or (B, n_frames)
    frame_ms : duration of one frame in ms
    """
    if codes.dim() == 2:
        # (B, n_frames) → (B, 1, n_frames)
        codes = codes.unsqueeze(1)

    n_frames = codes.shape[-1]
    packets: List[Packet] = []

    for i in range(n_frames):
        token_slice = codes[:, :, i : i + 1]  # (B, n_cb, 1)
        packets.append(Packet(
            seq=i,
            time_ms=i * frame_ms,
            tokens=token_slice,
            codebook_indices=token_slice,
        ))

    return packets


def packetize_rtp(
    codes: torch.Tensor,
    frame_ms: float,
    rtp_frame_ms: float = 20.0,
    num_codebooks: int = 1,
) -> List[Packet]:
    """Group codec frames into RTP-like packets of *rtp_frame_ms* duration.

    Parameters
    ----------
    codes : (B, n_codebooks, n_frames) or (B, n_frames)
    frame_ms : duration of one codec frame in ms
    rtp_frame_ms : target packet duration in ms (default 20 ms)
    """
    if codes.dim() == 2:
        codes = codes.unsqueeze(1)

    n_frames = codes.shape[-1]
    frames_per_packet = max(1, round(rtp_frame_ms / frame_ms))

    packets: List[Packet] = []
    seq = 0
    for start in range(0, n_frames, frames_per_packet):
        end = min(start + frames_per_packet, n_frames)
        token_slice = codes[:, :, start:end]  # (B, n_cb, chunk_frames)
        packets.append(Packet(
            seq=seq,
            time_ms=start * frame_ms,
            tokens=token_slice,
            codebook_indices=token_slice,
        ))
        seq += 1

    return packets


def packetize(
    codes: torch.Tensor,
    mode: str,
    frame_ms: float,
    num_codebooks: int = 1,
    rtp_frame_ms: float = 20.0,
) -> List[Packet]:
    """Unified entry point.

    Parameters
    ----------
    codes : (B, n_codebooks, n_frames)
    mode : ``"codec_frame"`` or ``"rtp_20ms"``
    frame_ms : per-frame duration in ms
    rtp_frame_ms : target RTP packet duration (only used for ``rtp_20ms``)
    """
    if mode == "codec_frame":
        return packetize_codec_frame(codes, frame_ms, num_codebooks)
    elif mode == "rtp_20ms":
        return packetize_rtp(codes, frame_ms, rtp_frame_ms, num_codebooks)
    else:
        raise ValueError(f"Unknown packetization mode: {mode}")


def packets_to_codes(
    packets: List[Packet],
    total_frames: int,
    num_codebooks: int,
    batch_size: int = 1,
) -> torch.Tensor:
    """Reconstruct a codes tensor from a (possibly lossy) packet list.

    Lost packets are filled with zeros (to be handled by PLC later).
    Returns (B, n_codebooks, total_frames) tensor.
    """
    device = None
    dtype = torch.long

    # Find device/dtype from first non-lost packet
    for pkt in packets:
        if not pkt.lost and pkt.tokens is not None:
            device = pkt.tokens.device if isinstance(pkt.tokens, torch.Tensor) else "cpu"
            dtype = pkt.tokens.dtype if isinstance(pkt.tokens, torch.Tensor) else torch.long
            break

    codes = torch.zeros(batch_size, num_codebooks, total_frames, dtype=dtype, device=device)

    for pkt in packets:
        if pkt.lost:
            continue
        t = pkt.tokens
        if isinstance(t, torch.Tensor):
            n_f = t.shape[-1]
            # Compute frame offset from seq and original packet size
            start_frame = _seq_to_frame_offset(pkt, packets)
            end_frame = min(start_frame + n_f, total_frames)
            codes[:, :, start_frame:end_frame] = t[:, :, : end_frame - start_frame]

    return codes


def _seq_to_frame_offset(pkt: Packet, all_packets: List[Packet]) -> int:
    """Compute the frame offset for a packet based on preceding packets."""
    offset = 0
    for p in all_packets:
        if p.seq == pkt.seq:
            break
        if isinstance(p.tokens, torch.Tensor):
            offset += p.tokens.shape[-1]
        else:
            offset += 1
    return offset
