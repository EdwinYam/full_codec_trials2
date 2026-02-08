#!/usr/bin/env python3
"""Gradio interactive demo for IMS Neural Codec Evaluation.

All data comes from real experiment results only.
Launch:  python demo/app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import gradio as gr
import numpy as np
import pandas as pd

# ── Paths ──
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS_DIR = ROOT / "reports"
EVAL_DIR = ROOT / "data" / "eval"

NO_DATA_HTML = (
    "<div style='padding:2em;text-align:center;color:#999'>"
    "<h3>No experiment data found</h3>"
    "<p>Run the pipeline first:<br>"
    "<code>python scripts/make_eval_set.py && python scripts/run_eval.py "
    "&& python reports/generate_reports.py</code></p></div>"
)


def _load_metrics() -> pd.DataFrame:
    for ext in ("parquet", "csv"):
        p = REPORTS_DIR / f"metrics_raw.{ext}"
        if p.exists():
            df = pd.read_parquet(p) if ext == "parquet" else pd.read_csv(p)
            if "status" in df.columns:
                df = df[df["status"] == "OK"].copy()
            for col in ["loss_model", "packetization", "drop_policy", "plc_method"]:
                if col in df.columns:
                    df[col] = df[col].fillna("none")
            return df
    return pd.DataFrame()


def _load_complexity() -> pd.DataFrame:
    p = REPORTS_DIR / "complexity.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def _load_streaming() -> pd.DataFrame:
    p = REPORTS_DIR / "latency_streaming.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# ── Pre-compute aggregations ──
print("[demo] Loading data...", flush=True)
DF = _load_metrics()
DF_COMP = _load_complexity()
DF_STREAM = _load_streaming()
print(f"[demo] metrics={len(DF)} rows, complexity={len(DF_COMP)} rows", flush=True)


def _noloss_table() -> str:
    if DF.empty:
        return NO_DATA_HTML
    noloss = DF[DF["loss_model"] == "none"]
    if noloss.empty:
        return "<p>No no-loss data.</p>"
    agg = noloss.groupby("codec").agg(
        bitrate_kbps=("bitrate_kbps", "mean"),
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
    ).reset_index().sort_values("pesq_nb", ascending=False).round(4)
    if not DF_STREAM.empty:
        agg = agg.merge(
            DF_STREAM[["codec", "algo_latency_ms", "latency_ok"]].drop_duplicates(),
            on="codec", how="left",
        )
    return agg.to_html(index=False, classes="table")


def _robustness_table(loss_model: str, packetization: str, plc_method: str) -> str:
    if DF.empty:
        return NO_DATA_HTML
    sub = DF[
        (DF["loss_model"] == loss_model)
        & (DF["packetization"] == packetization)
        & (DF["plc_method"] == plc_method)
        & (DF["loss_model"] != "none")
    ]
    if sub.empty:
        return "<p>No data for this combination.</p>"
    agg = sub.groupby(["codec", "loss_rate", "drop_policy"]).agg(
        pesq_nb=("pesq_nb", "mean"),
        stoi=("stoi", "mean"),
    ).reset_index().sort_values(["codec", "loss_rate"]).round(4)
    return agg.to_html(index=False, classes="table")


def _importance_table() -> str:
    if DF.empty:
        return NO_DATA_HTML
    loss_df = DF[DF["loss_model"] != "none"]
    if loss_df.empty:
        return "<p>No loss data.</p>"
    agg = loss_df.groupby(
        ["codec", "loss_model", "loss_rate", "packetization", "drop_policy"]
    ).agg(pesq_nb=("pesq_nb", "mean"), stoi=("stoi", "mean")).reset_index()
    rand_df = agg[agg["drop_policy"] == "random_drop"]
    imp_df = agg[agg["drop_policy"] == "importance_drop"]
    keys = ["codec", "loss_model", "loss_rate", "packetization"]
    merged = rand_df.merge(imp_df, on=keys, suffixes=("_rand", "_imp"), how="inner")
    if merged.empty:
        return "<p>Need both random_drop and importance_drop data.</p>"
    merged["pesq_gain"] = merged["pesq_nb_imp"] - merged["pesq_nb_rand"]
    merged["stoi_gain"] = merged["stoi_imp"] - merged["stoi_rand"]
    out = merged[keys + ["pesq_gain", "stoi_gain"]].round(4)
    return out.to_html(index=False, classes="table")


def _complexity_table() -> str:
    if DF_COMP.empty:
        return NO_DATA_HTML
    return DF_COMP.round(4).to_html(index=False, classes="table")


def _audio_compare(lang: str, utt_idx: int, codec: str) -> tuple:
    """Return (ref_path, metrics_dict)."""
    if DF.empty:
        return None, {"error": "No data"}
    # Find reference WAV
    lang_dir = EVAL_DIR / lang
    if not lang_dir.exists():
        return None, {"error": f"No audio for lang={lang}"}
    wavs = sorted(lang_dir.glob("*.wav"))
    if not wavs:
        return None, {"error": f"No WAV files in {lang_dir}"}
    idx = min(utt_idx, len(wavs) - 1)
    ref_path = str(wavs[idx])
    utt_id = wavs[idx].stem
    # Metrics
    cond = DF[(DF["codec"] == codec) & (DF["utt_id"] == utt_id) & (DF["loss_model"] == "none")]
    if cond.empty:
        return ref_path, {"utt_id": utt_id, "note": "No metrics for this combo"}
    row = cond.iloc[0]
    m = {
        "utt_id": utt_id,
        "codec": codec,
        "pesq_nb": round(float(row.get("pesq_nb", 0)), 4) if pd.notna(row.get("pesq_nb")) else None,
        "stoi": round(float(row.get("stoi", 0)), 4) if pd.notna(row.get("stoi")) else None,
    }
    if "si_sdr" in row and pd.notna(row.get("si_sdr")):
        m["si_sdr_db"] = round(float(row["si_sdr"]), 2)
    return ref_path, m


# ── Determine dropdown choices from real data ──
CODECS = sorted(DF["codec"].unique().tolist()) if not DF.empty else ["none"]
LANGS = sorted(DF["lang"].dropna().unique().tolist()) if not DF.empty else ["en"]
LOSS_MODELS = sorted(set(DF["loss_model"].unique()) - {"none"}) if not DF.empty else ["iid"]
PACK_MODES = sorted(DF["packetization"].dropna().unique().tolist()) if not DF.empty else ["codec_frame"]
PLC_METHODS = sorted(set(DF["plc_method"].unique()) - {"none"}) if not DF.empty else ["repeat_last"]

CSS = """
.table { width:100%; border-collapse:collapse; font-size:0.9em; }
.table th, .table td { border:1px solid #ddd; padding:6px 10px; text-align:right; }
.table th { background:#f5f5f5; }
"""

print("[demo] Building Gradio app...", flush=True)

with gr.Blocks(
    title="IMS Neural Codec Evaluation",
    theme=gr.themes.Soft(),
    css=CSS,
) as app:
    gr.Markdown(
        "# IMS Neural Codec Evaluation Dashboard\n"
        "All data shown is from **real experiment results only**."
    )

    # ── Tab 1: Audio Comparison ──
    with gr.Tab("Audio Comparison"):
        gr.Markdown("## Listen to reference audio and view metrics per codec/utterance")
        with gr.Row():
            lang_dd = gr.Dropdown(LANGS, label="Language", value=LANGS[0])
            utt_slider = gr.Slider(0, 9, step=1, value=0, label="Utterance Index")
            codec_dd = gr.Dropdown(CODECS, label="Codec", value=CODECS[0])
        ref_audio = gr.Audio(label="Reference Audio", type="filepath")
        metrics_json = gr.JSON(label="Metrics")

        def _update_audio(lang, utt_idx, codec):
            path, m = _audio_compare(lang, int(utt_idx), codec)
            return path, m

        for comp in [lang_dd, utt_slider, codec_dd]:
            comp.change(_update_audio, [lang_dd, utt_slider, codec_dd], [ref_audio, metrics_json])

    # ── Tab 2: No-Loss Leaderboard ──
    with gr.Tab("No-Loss Leaderboard"):
        gr.Markdown("## Codec quality without packet loss (averaged over all utterances)")
        gr.HTML(_noloss_table())

    # ── Tab 3: Robustness ──
    with gr.Tab("Robustness Dashboard"):
        gr.Markdown("## PESQ / STOI under packet loss conditions")
        with gr.Row():
            rob_loss = gr.Dropdown(LOSS_MODELS, label="Loss Model", value=LOSS_MODELS[0])
            rob_pack = gr.Dropdown(PACK_MODES, label="Packetization", value=PACK_MODES[0])
            rob_plc = gr.Dropdown(PLC_METHODS, label="PLC Method", value=PLC_METHODS[0])
        rob_html = gr.HTML(_robustness_table(LOSS_MODELS[0], PACK_MODES[0], PLC_METHODS[0]))

        for comp in [rob_loss, rob_pack, rob_plc]:
            comp.change(_robustness_table, [rob_loss, rob_pack, rob_plc], rob_html)

    # ── Tab 4: Importance Gain ──
    with gr.Tab("Importance Gain"):
        gr.Markdown(
            "## Importance-Drop vs Random-Drop Gain\n"
            "Positive = importance-aware dropping is better."
        )
        gr.HTML(_importance_table())

    # ── Tab 5: Complexity ──
    with gr.Tab("Complexity"):
        gr.Markdown("## Encoder / Decoder Profiling")
        gr.HTML(_complexity_table())

    gr.Markdown(
        "\n---\n*IMS Neural Codec Evaluation | "
        "Data: LibriSpeech (EN), AISHELL (zh-CN) | "
        "Metrics: PESQ NB MOS-LQO, STOI, SI-SDR*"
    )

print("[demo] App built, launching...", flush=True)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
