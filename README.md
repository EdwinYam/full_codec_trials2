# IMS Neural Codec Evaluation Framework

Comprehensive evaluation framework for neural audio codecs under packet loss conditions, targeting IMS/VoIP scenarios.

## Features

- **9 Neural Codecs**: EnCodec, AudioDec, HILCodec, Mimi, PAST, FocalCodec-Stream, DAC, Lyra v2
- **Packet Loss Simulation**: i.i.d. random + Gilbert-Elliott bursty (ITU G.1050 inspired)
- **Packetization Modes**: codec-native frames + RTP-like 20ms packets
- **Drop Policies**: random drop vs importance-aware drop (RVQ layer priority, anchor frames, multi-stream)
- **PLC Concealment**: repeat-last, zero-fill, token interpolation
- **Metrics**: PESQ NB MOS-LQO, STOI, SI-SDR (optional)
- **Profiling**: Params, FLOPs, RTF (CPU 1/4-thread + GPU), WMOPS (approx)
- **Gradio Demo**: Interactive 5-tab dashboard for result visualization

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare eval dataset (20 files: EN/zh-CN/zh-TW)
python scripts/make_eval_set.py

# 3. Run full evaluation
python scripts/run_eval.py

# 4. Generate markdown reports
python reports/generate_reports.py

# 5. Launch interactive demo
python demo/app.py
```

## Project Structure

```
configs/                    # YAML config (single source of truth)
codec_wrappers/             # Unified codec wrapper interface (8 codecs)
loss_sim/                   # Packet loss models (i.i.d. + Gilbert-Elliott)
drop_policy/                # Random vs importance-aware dropping
plc/                        # Packet loss concealment methods
metrics/                    # PESQ NB, STOI, SI-SDR
profiling/                  # Complexity & latency measurement
scripts/                    # Data prep + main runner
reports/                    # Report generator + output tables
demo/                       # Gradio interactive dashboard
data/eval/                  # (generated) 20-file eval set
```

## Configuration

All experiment parameters are in `configs/ims_neural_codec_eval.yaml`:
- Audio settings (sample rate, latency budget)
- Candidate codec list
- Dataset config (languages, seed, clip duration)
- Loss model parameters
- Drop policy rules
- PLC methods
- Metric selection
- Runtime settings (CPU/GPU)

## Reports

After running the evaluation, three markdown tables are generated:

1. **No-Loss Leaderboard** -- codec quality without loss
2. **Robustness Table** -- quality degradation under loss (by loss model, packetization, drop policy, PLC)
3. **Importance-Drop Gain** -- benefit of importance-aware dropping vs random

## Third-Party Dependencies

Some codecs require additional setup:
- **AudioDec**: `git clone https://github.com/facebookresearch/AudioDec third_party/AudioDec`
- **HILCodec**: `git clone https://github.com/aask1357/hilcodec third_party/hilcodec`
- **Lyra v2**: `pip install pylyra` (may require Bazel build)
