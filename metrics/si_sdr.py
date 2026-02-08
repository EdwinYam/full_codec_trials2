"""SI-SDR (Scale-Invariant Signal-to-Distortion Ratio).

Optional metric -- helps diagnose "robotic noise vs intelligibility loss".
"""

from __future__ import annotations

import numpy as np
import torch


def compute_si_sdr(
    ref: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    sr: int | None = None,  # not used, kept for API consistency
) -> float:
    """Compute SI-SDR in dB.

    Parameters
    ----------
    ref : reference signal, 1-D
    deg : degraded signal, same length
    sr  : (unused, for API consistency)

    Returns
    -------
    SI-SDR in dB (higher is better)
    """
    ref_np = _to_numpy_1d(ref)
    deg_np = _to_numpy_1d(deg)

    min_len = min(len(ref_np), len(deg_np))
    ref_np = ref_np[:min_len]
    deg_np = deg_np[:min_len]

    return float(_si_sdr_numpy(ref_np, deg_np))


def _si_sdr_numpy(ref: np.ndarray, est: np.ndarray) -> float:
    """Compute SI-SDR using numpy."""
    ref = ref - np.mean(ref)
    est = est - np.mean(est)

    dot = np.dot(ref, est)
    s_ref_energy = np.dot(ref, ref)

    if s_ref_energy < 1e-10:
        return float("nan")

    proj = dot / s_ref_energy * ref
    noise = est - proj

    si_sdr_val = 10.0 * np.log10(
        np.dot(proj, proj) / (np.dot(noise, noise) + 1e-10) + 1e-10
    )
    return si_sdr_val


def _to_numpy_1d(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim > 1:
        x = x.mean(axis=0)
    return x
