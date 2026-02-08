"""Complexity and latency profiling for codec encoder/decoder.

Measures:
  - Params count + model weight size (FP32)
  - MACs / FLOPs per second of audio
  - RTF (Real-Time Factor) on CPU (1-thread, 4-thread) and GPU
  - WMOPS_approx = FLOPs/s / 1e6
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import torch

from codec_wrappers.base import CodecWrapper


@dataclass
class ComplexityResult:
    codec_name: str
    component: str           # "encoder" or "decoder"
    params_total: int
    params_trainable: int
    model_size_mb: float
    macs_per_sec_audio: float  # MACs per second of audio
    flops_per_sec_audio: float # FLOPs ≈ 2 * MACs
    wmops_approx: float        # FLOPs/s / 1e6
    rtf_cpu_1thread: float
    rtf_cpu_4thread: float
    rtf_gpu: Optional[float]
    notes: str = ""


def profile_codec(
    codec: CodecWrapper,
    audio_dur_s: float = 5.0,
    warmup_runs: int = 3,
    timed_runs: int = 10,
    device_gpu: str = "cuda",
) -> dict[str, ComplexityResult]:
    """Profile a codec's encoder and decoder.

    Returns
    -------
    dict with keys ``"encoder"`` and ``"decoder"``, each a ComplexityResult.
    """
    sr = codec.native_sr
    total_samples = int(sr * audio_dur_s)
    wav = torch.randn(1, total_samples)

    results = {}

    # ── Params counting ──
    enc_params, dec_params = _count_params(codec)

    # ── Encoder profiling ──
    enc_macs = _estimate_macs_encode(codec, wav, sr)
    rtf_enc_cpu1 = _measure_rtf_encode(codec, wav, sr, "cpu", 1, warmup_runs, timed_runs, audio_dur_s)
    rtf_enc_cpu4 = _measure_rtf_encode(codec, wav, sr, "cpu", 4, warmup_runs, timed_runs, audio_dur_s)
    rtf_enc_gpu = None
    if torch.cuda.is_available():
        try:
            rtf_enc_gpu = _measure_rtf_encode(codec, wav, sr, device_gpu, 1, warmup_runs, timed_runs, audio_dur_s)
        except Exception:
            rtf_enc_gpu = None

    enc_flops = enc_macs * 2
    results["encoder"] = ComplexityResult(
        codec_name=codec.name,
        component="encoder",
        params_total=enc_params["total"],
        params_trainable=enc_params["trainable"],
        model_size_mb=enc_params["size_mb"],
        macs_per_sec_audio=enc_macs / audio_dur_s,
        flops_per_sec_audio=enc_flops / audio_dur_s,
        wmops_approx=enc_flops / audio_dur_s / 1e6,
        rtf_cpu_1thread=rtf_enc_cpu1,
        rtf_cpu_4thread=rtf_enc_cpu4,
        rtf_gpu=rtf_enc_gpu,
    )

    # ── Decoder profiling ──
    # First encode to get tokens
    try:
        with torch.no_grad():
            tokens, meta = codec.encode(wav, sr)
    except Exception:
        tokens, meta = None, None

    if tokens is not None:
        dec_macs = _estimate_macs_decode(codec, tokens, meta)
        rtf_dec_cpu1 = _measure_rtf_decode(codec, tokens, meta, "cpu", 1, warmup_runs, timed_runs, audio_dur_s)
        rtf_dec_cpu4 = _measure_rtf_decode(codec, tokens, meta, "cpu", 4, warmup_runs, timed_runs, audio_dur_s)
        rtf_dec_gpu = None
        if torch.cuda.is_available():
            try:
                rtf_dec_gpu = _measure_rtf_decode(codec, tokens, meta, device_gpu, 1, warmup_runs, timed_runs, audio_dur_s)
            except Exception:
                rtf_dec_gpu = None
        dec_flops = dec_macs * 2
    else:
        dec_macs = 0
        dec_flops = 0
        rtf_dec_cpu1 = float("inf")
        rtf_dec_cpu4 = float("inf")
        rtf_dec_gpu = None

    results["decoder"] = ComplexityResult(
        codec_name=codec.name,
        component="decoder",
        params_total=dec_params["total"],
        params_trainable=dec_params["trainable"],
        model_size_mb=dec_params["size_mb"],
        macs_per_sec_audio=dec_macs / audio_dur_s,
        flops_per_sec_audio=dec_flops / audio_dur_s,
        wmops_approx=dec_flops / audio_dur_s / 1e6,
        rtf_cpu_1thread=rtf_dec_cpu1,
        rtf_cpu_4thread=rtf_dec_cpu4,
        rtf_gpu=rtf_dec_gpu,
    )

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _count_params(codec: CodecWrapper) -> tuple[dict, dict]:
    """Count parameters for encoder and decoder separately.

    Returns two dicts: (encoder_params, decoder_params).
    Each dict has keys: total, trainable, size_mb.
    """
    model = getattr(codec, "model", None) or getattr(codec, "_model", None)

    if model is None or not isinstance(model, torch.nn.Module):
        empty = {"total": 0, "trainable": 0, "size_mb": 0.0}
        return empty, empty

    # Try to separate encoder / decoder if the model exposes them
    encoder_mod = getattr(model, "encoder", None)
    decoder_mod = getattr(model, "decoder", None)

    if encoder_mod is not None and isinstance(encoder_mod, torch.nn.Module):
        enc_info = _module_params(encoder_mod)
    else:
        enc_info = _module_params(model)

    if decoder_mod is not None and isinstance(decoder_mod, torch.nn.Module):
        dec_info = _module_params(decoder_mod)
    else:
        dec_info = _module_params(model)

    return enc_info, dec_info


def _module_params(mod: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in mod.parameters())
    trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in mod.parameters()) / (1024 * 1024)
    return {"total": total, "trainable": trainable, "size_mb": size_mb}


def _estimate_macs_encode(codec: CodecWrapper, wav: torch.Tensor, sr: int) -> float:
    """Estimate MACs for the encoder. Uses ptflops if available, else rough estimate."""
    try:
        from ptflops import get_model_complexity_info
        model = getattr(codec, "model", None) or getattr(codec, "_model", None)
        encoder_mod = getattr(model, "encoder", model)
        if isinstance(encoder_mod, torch.nn.Module):
            macs, _ = get_model_complexity_info(
                encoder_mod,
                (1, wav.shape[-1]),
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            )
            return macs
    except Exception:
        pass

    # Rough estimate: params × sequence_length × 2
    model = getattr(codec, "model", None) or getattr(codec, "_model", None)
    if model and isinstance(model, torch.nn.Module):
        params = sum(p.numel() for p in model.parameters())
        return params * 2.0
    return 0.0


def _estimate_macs_decode(codec: CodecWrapper, tokens, meta) -> float:
    """Estimate MACs for the decoder."""
    try:
        from ptflops import get_model_complexity_info
        model = getattr(codec, "model", None) or getattr(codec, "_model", None)
        decoder_mod = getattr(model, "decoder", model)
        if isinstance(decoder_mod, torch.nn.Module) and isinstance(tokens, torch.Tensor):
            macs, _ = get_model_complexity_info(
                decoder_mod,
                tuple(tokens.shape[1:]),
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            )
            return macs
    except Exception:
        pass

    model = getattr(codec, "model", None) or getattr(codec, "_model", None)
    if model and isinstance(model, torch.nn.Module):
        params = sum(p.numel() for p in model.parameters())
        return params * 2.0
    return 0.0


def _measure_rtf_encode(
    codec: CodecWrapper,
    wav: torch.Tensor,
    sr: int,
    device: str,
    num_threads: int,
    warmup: int,
    runs: int,
    audio_dur_s: float,
) -> float:
    """Measure Real-Time Factor for encoding."""
    if device == "cpu":
        torch.set_num_threads(num_threads)

    wav_dev = wav.to(device)

    # Warmup
    for _ in range(warmup):
        try:
            with torch.no_grad():
                codec.encode(wav_dev, sr)
        except Exception:
            return float("inf")

    if "cuda" in device:
        torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            codec.encode(wav_dev, sr)
        if "cuda" in device:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    avg_time = sum(times) / len(times)
    return avg_time / audio_dur_s


def _measure_rtf_decode(
    codec: CodecWrapper,
    tokens,
    meta,
    device: str,
    num_threads: int,
    warmup: int,
    runs: int,
    audio_dur_s: float,
) -> float:
    """Measure Real-Time Factor for decoding."""
    if device == "cpu":
        torch.set_num_threads(num_threads)

    if isinstance(tokens, torch.Tensor):
        tokens_dev = tokens.to(device)
    else:
        tokens_dev = tokens

    for _ in range(warmup):
        try:
            with torch.no_grad():
                codec.decode(tokens_dev, meta)
        except Exception:
            return float("inf")

    if "cuda" in device:
        torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            codec.decode(tokens_dev, meta)
        if "cuda" in device:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    avg_time = sum(times) / len(times)
    return avg_time / audio_dur_s
