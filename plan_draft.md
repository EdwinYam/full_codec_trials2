## Q4 — Typical packet drop pattern: random or burst?

**Both, but “bursty” is the realistic default.** In IP/RTP voice, losses often come from queue drops / congestion / reroute events, which tends to create **clusters of consecutive losses (bursts)** rather than perfectly independent i.i.d. loss; ITU’s network model explicitly calls out bursty loss and models it with a **Gilbert-Elliott (two-state Markov) model**. ([ITU][1])
For VoIP monitoring, RTCP-XR (RFC 3611) also emphasizes measuring **burstiness** (not just average loss). ([datatracker.ietf.org][2])

**So the plan should always run:**

* **i.i.d. random loss** (baseline / easier to compare),
* **bursty loss** (Gilbert-Elliott / Markov), because that’s closer to reality. ([ITU][1])

---

## Pretrained neural codec shortlist (tryable today)

> You asked: “more neural codecs with pretrained models” — below are the ones that are *actually runnable with published weights*, plus a few mature RTC baselines.

| Codec                         | Pretrained weights                                                   | Streaming/causal claim                                               |                            Low-bitrate mode(s) | Why it’s relevant to your goal                                                                                         |
| ----------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------: | ---------------------------------------------------------------------------------------------------------------------- |
| **Mimi (Kyutai)**             | HF model: `kyutai/mimi` ([Hugging Face][3])                          | “Streaming encoder-decoder” stated in model card ([Hugging Face][3]) | ~sub-kbps to ~1 kbps family (varies by config) | RVQ-style layering → natural **token importance** (keep early layers, drop later).                                     |
| **NeMo NanoCodec (NVIDIA)**   | HF: `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps` ([ETSI][4])       | (verify in code; weights exist)                                      |          **0.6 kbps** model exists ([ETSI][4]) | Multi-codebook → easy “drop less important streams first”. Note HF warns 0.6 kbps is aimed at fine-tuning. ([ETSI][4]) |
| **FocalCodec (causal)**       | HF causal ckpt: `lucadellalib/focalcodec_50hz_4k_causal` ([3GPP][5]) | “causal” checkpoint explicitly                                       |   ~0.6 kbps (derived from 50 Hz × 4k codebook) | Ultra-low bitrate + causal checkpoint; token-importance needs a design (time/anchors/bit-planes).                      |
| **Stable Codec (speech-16k)** | HF: `stabilityai/stable-codec-speech-16k` ([Hugging Face][6])        | (verify in code; weights exist)                                      |                low-bitrate speech coding focus | Good quality baseline; may be heavy for modem-class real-time (your measurement will decide).                          |
| **SoCodec (Chinese-only)**    | GitHub + weights in README ([IET Research][7])                       | (verify; frame-based)                                                |                   sub-kbps reported by authors | Great for **Chinese**, and the “importance” idea is baked into the design (good for UEP tests).                        |
| **TiCodec**                   | GitHub + HF model link ([Google Drive][8])                           | (verify)                                                             |                    low-bitrate speech oriented | Has **time-invariant** vs frame codes → perfect “must-deliver vs droppable” token split.                               |
| **Lyra v2 (baseline)**        | GitHub releases include TFLite models ([Google Open Source Blog][9]) | Designed for realtime                                                |                                      3.2+ kbps | Not <1 kbps, but strong RTC reference, includes PLC hooks in its ecosystem. ([Google Open Source Blog][9])             |
| **EnCodec (baseline)**        | Meta repo has pretrained models ([GitHub][10])                       | widely used for chunked inference                                    |                                      ≥1.5 kbps | Good RVQ baseline + stable tooling, even if not sub-kbps. ([GitHub][10])                                               |
| **DAC (baseline)**            | HF + repo weights ([Hugging Face][11])                               | supports chunk processing (varies)                                   |                                        ~8 kbps | Useful “audio-quality ceiling” baseline; not your target bitrate. ([Hugging Face][11])                                 |

---

## Refined plan (agent-ready), now **configurable**, **≤120 ms latency target**, and **only 20 files**

### 0) One config file drives everything (default SR=16 kHz)

Create `configs/ims_codec_eval.yaml`:

```yaml
audio:
  sample_rate: 16000          # default, configurable
  pesq_nb_rate: 8000          # PESQ NB MOS-LQO requires 8 kHz
  max_latency_ms: 120         # your requirement

eval_set:
  total_files: 20
  per_lang:
    en: 10
    zh_cn: 5
    zh_tw: 5
  sources:
    en: librispeech_test_clean
    zh_cn: aishell1_test
    zh_tw: common_voice_zh_TW
  seed: 42
  clip_seconds:
    min: 4
    max: 10

packetization:
  modes: [codec_frame, rtp_20ms]   # your requirement “both”
  rtp_frame_ms: 20

loss:
  models:
    - type: iid
      loss_rates: [0.01, 0.03, 0.05, 0.10, 0.20]
    - type: gilbert_elliott
      avg_loss_rates: [0.03, 0.05, 0.10]
      avg_burst_lengths_packets: [2, 4, 6]  # up to 120 ms at 20 ms/packet
  trials_per_condition: 3

drop_policy:
  - name: random_drop
  - name: importance_drop
    rules:
      rvq_drop_last_codebooks: true        # Mimi/EnCodec-style
      multistream_drop_detail_first: true  # NanoCodec/SoCodec-style
      keep_time_invariant_codes: true      # TiCodec-style
      anchor_frames: true                  # single-codebook: keep periodic anchors

concealment_plc:
  enabled: true
  methods: [repeat_last, zero_fill, token_interp]
  # optional later:
  # - lightweight_token_predictor_plc

metrics:
  compute: [pesq_nb_moslqo, stoi]
  optional: [si_sdr]
```

**Dataset sources to implement (20 files only):**

* `common_voice_zh-TW` exists on HF and is labeled zh-TW. ([Hugging Face][12])
* AISHELL is a standard open Mandarin corpus (zh-CN). ([openslr.org][13])

### 1) Data step (fast): build the 20-file eval set

Agent writes `scripts/make_eval_set.py`:

* Download via `datasets` (HF)
* Sample `per_lang` files with fixed seed
* Save to `data/eval/{en,zh_cn,zh_tw}/...wav` and `manifest.jsonl`

### 2) Codec adapters (pretrained-only) + streaming verification

For each codec wrapper:

* `encode(wav)->tokens/bitstream + meta`
* `decode(tokens/meta)->wav_hat`
* **Streaming test**: run in chunks and record:

  * lookahead (ms)
  * processing time per chunk
  * end-to-end algorithmic latency estimate
* Any codec failing **≤120 ms** is still recorded but flagged “latency fail”.

### 3) Complexity reporting (what you asked: FLOPs + “WMOPS” style)

For each codec **encoder and decoder separately**:

* **Params + model size**
* **MAC/s and FLOP/s** from a profiler (normalize per second of audio)
* **RTF** on CPU and (if used) GPU
* **WMOPS_approx** reported as `MAC/s ÷ 1e6` (clearly labeled “approx”, since true ITU WMOPS is fixed-point op-weighted)

### 4) Packet loss experiments (both patterns + both packetizations)

For each `{codec, packetization_mode}`:

1. **No-loss** reconstruction
2. Loss sweep:

   * **i.i.d.** (random erasures)
   * **Gilbert-Elliott bursty loss** (two-state Markov), because burstiness is the realistic voice-network case. ([ITU][1])
3. For each loss realization:

   * **A. random drop**
   * **B. importance-aware drop** (codec-specific rules from config)

### 5) Metrics (small set, aligned to your requirement)

For every reconstruction:

* **PESQ NB MOS-LQO** (resample to 8 kHz first)
* **STOI**
* Optional: SI-SDR (helps diagnose “robotic noise vs intelligibility loss”)

### 6) Outputs you’ll use to pick the winner (all markdown tables)

Agent produces:

1. **Info/Stats table (no-loss)**
   `{codec, sr, bitrate, latency_ms, params, FLOPs/s, WMOPS_approx, RTF_encode, RTF_decode, PESQ_NB, STOI}`
2. **Robustness table @ loss rates** (separate for iid vs burst, and codec_frame vs rtp_20ms)
   `{codec, loss_model, loss_rate, drop_policy, PLC_method, PESQ_NB, STOI, ΔPESQ, ΔSTOI}`
3. **Token priority gain table**
   Compare **importance_drop vs random_drop** at same effective loss budget.

---

## Default choices (based on what you told me)

* **Default SR**: 16 kHz (configurable).
* **Latency cap**: ≤120 ms (flag violations).
* **Packetization**: run **both** codec-native frames and **20 ms RTP-like** packets.
* **Loss**: run **both** i.i.d and bursty (GE), because voice losses are bursty in practice. ([ITU][1])
* **Chinese**: include both **zh-CN** (AISHELL) and **zh-TW** (Common Voice zh-TW) in the 20-file set. ([openslr.org][13])


[1]: https://www.itu.int/rec/dologin_pub.asp?id=T-REC-G.1050-200711-S%21%21PDF-E&lang=e&type=items&utm_source=chatgpt.com "G.1050"
[2]: https://datatracker.ietf.org/doc/html/rfc3611?utm_source=chatgpt.com "RFC 3611 - RTP Control Protocol Extended Reports (RTCP XR)"
[3]: https://huggingface.co/kyutai/mimi?utm_source=chatgpt.com "kyutai/mimi"
[4]: https://www.etsi.org/deliver/etsi_tr/126900_126999/126976/16.00.00_60/tr_126976v160000p.pdf?utm_source=chatgpt.com "ETSI TR 126 976 V16.0.0 (2020-09)"
[5]: https://www.3gpp.org/ftp/tsg_sa/wg4_codec/TSGS4_130_Orlando/Inbox/Drafts/Plenary/S4-242xxx%205G%20RTP%20WID.docx?utm_source=chatgpt.com "S4-242xxx 5G RTP WID.docx"
[6]: https://huggingface.co/stabilityai/stable-codec-speech-16k?utm_source=chatgpt.com "stabilityai/stable-codec-speech-16k"
[7]: https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-com.2011.0701?utm_source=chatgpt.com "Burst packet loss and enhanced packet loss‐based quality ..."
[8]: https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2025?authuser=0%EF%BC%89%E3%80%82&utm_source=chatgpt.com "FSW - Challenge 2025"
[9]: https://opensource.googleblog.com/2022/09/lyra-v2-a-better-faster-and-more-versatile-speech-codec.html?utm_source=chatgpt.com "Lyra V2 - a better, faster, and more versatile speech codec"
[10]: https://github.com/facebookresearch/encodec?utm_source=chatgpt.com "facebookresearch/encodec: State-of-the-art deep learning ..."
[11]: https://huggingface.co/docs/transformers/en/model_doc/dac?utm_source=chatgpt.com "DAC"
[12]: https://huggingface.co/datasets/JacobLinCool/common_voice_19_0_zh-TW?utm_source=chatgpt.com "JacobLinCool/common_voice_19_0_zh-TW · Datasets at ..."
[13]: https://www.openslr.org/33/?utm_source=chatgpt.com "Aishell"




### Rule 0 (added): **Every candidate must be tested**

In the harness, **the candidate list is the source of truth**. The runner must iterate **all codecs × all packetizations × all loss models × all drop policies × all PLC modes**.
If a codec fails (install, OOM, incompatible SR, etc.), it still gets a row in results with `status=FAIL` and a `reason`.

---

## Mandatory candidate set to merge (all are streamable + have pretrained weights)

| Candidate (streamable)                           | Pretrained weights                           | Where to run from           | Notes for your eval harness                                                                      |
| ------------------------------------------------ | -------------------------------------------- | --------------------------- | ------------------------------------------------------------------------------------------------ |
| **EnCodec (causal 24k model)**                   | ✅ provided by authors                        | GitHub / Transformers       | EnCodec repo states it provides a **causal 24 kHz** model. ([GitHub][1])                         |
| **AudioDec**                                     | ✅ release includes pretrained models         | GitHub releases             | AudioDec repo + releases mention the `exp` folder includes **pre-trained models**. ([GitHub][2]) |
| **HILCodec**                                     | ✅ ONNX weights included                      | GitHub (onnx dir)           | Repo states **pre-trained model parameters are provided in `onnx/`**. ([GitHub][3])              |
| **Mimi (Kyutai)**                                | ✅ HF model                                   | Hugging Face / Transformers | Model card explicitly says **streaming encoder-decoder**. ([Hugging Face][4])                    |
| **PAST (causal variant)**                        | ✅ HF model                                   | Hugging Face                | HF model page says a **streamable, causal variant** exists. ([Hugging Face][5])                  |
| **FocalCodec-Stream (causal distillation line)** | ✅ HF causal checkpoints (e.g., 50 Hz causal) | Hugging Face                | Causal checkpoint explicitly references **FocalCodec-Stream** preprint. ([Hugging Face][6])      |

| Codec                         | Pretrained weights                                                   | Streaming/causal claim                                               |                            Low-bitrate mode(s) | Why it’s relevant to your goal                                                                                         |
| ----------------------------- | -------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------: | ---------------------------------------------------------------------------------------------------------------------- |
| **Lyra v2 (baseline, must evaluate)**        | GitHub releases include TFLite models ([Google Open Source Blog][9]) | Designed for realtime                                                |                                      3.2+ kbps | Not <1 kbps, but strong RTC reference, includes PLC hooks in its ecosystem. ([Google Open Source Blog][9])             |
| **Stable Codec (speech-16k, must evaluate)** | HF: `stabilityai/stable-codec-speech-16k` ([Hugging Face][6])        | (verify in code; weights exist)                                      |                low-bitrate speech coding focus | Good quality baseline; may be heavy for modem-class real-time (your measurement will decide).                          |
| **SoCodec (Chinese-only)**    | GitHub + weights in README ([IET Research][7])                       | (verify; frame-based)                                                |                   sub-kbps reported by authors | Great for **Chinese**, and the “importance” idea is baked into the design (good for UEP tests).                        |
| **NeMo NanoCodec (NVIDIA)**   | HF: `nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps` ([ETSI][4])       | (verify in code; weights exist)                                      |          **0.6 kbps** model exists ([ETSI][4]) | Multi-codebook → easy “drop less important streams first”. Note HF warns 0.6 kbps is aimed at fine-tuning. ([ETSI][4]) |
| **FocalCodec (causal)**       | HF causal ckpt: `lucadellalib/focalcodec_50hz_4k_causal` ([3GPP][5]) | “causal” checkpoint explicitly                                       |   ~0.6 kbps (derived from 50 Hz × 4k codebook) | Ultra-low bitrate + causal checkpoint; token-importance needs a design (time/anchors/bit-planes).                      |
| **TiCodec**                   | GitHub + HF model link ([Google Drive][8])                           | (verify)                                                             |                    low-bitrate speech oriented | Has **time-invariant** vs frame codes → perfect “must-deliver vs droppable” token split.                               |
| **EnCodec (baseline)**        | Meta repo has pretrained models ([GitHub][10])                       | widely used for chunked inference                                    |                                      ≥1.5 kbps | Good RVQ baseline + stable tooling, even if not sub-kbps. ([GitHub][10])                                               |
| **DAC (baseline)**            | HF + repo weights ([Hugging Face][11])                               | supports chunk processing (varies)                                   |                                        ~8 kbps | Useful “audio-quality ceiling” baseline; not your target bitrate. ([Hugging Face][11])                                 |

> Your pasted table also listed other models (DAC, BigCodec, SpeechTokenizer, etc.) as **non-streaming** in that comparison. I’m not forcing them into the “must-run” set, but you can add them as baselines via the config if you still want “evaluate everything” across a larger list.

---

## Updated plan (agent-ready), with your constraints baked in

Key constraints now:

* **Sample rate configurable** (default **16 kHz**)
* **Latency target ≤ 120 ms** (flag violations, don’t auto-drop)
* **Packetization: both codec-native + RTP-like 20 ms**
* **Loss pattern: both random + bursty**
* **Compute: measure on both CPU and GPU**
* **Data: only ~20 files total** (EN + zh-CN + zh-TW)

---

## 1) Single config drives everything

Create `configs/ims_neural_codec_eval.yaml`:

```yaml
rule:
  test_all_candidates: true   # Rule 0: never skip; only mark FAIL

audio:
  sample_rate_hz: 16000       # default; can override
  pesq_nb_rate_hz: 8000
  latency_budget_ms: 120

candidates_must_test:
  - encodec
  - audiodec
  - hilcodec
  - mimi
  - past
  - focalcodec_stream

# Optional: add more baselines later (still must-run if listed)
candidates_optional:
  # - lyra_v2
  # - dac
  # - bigcodec
  # - wavtokenizer

dataset:
  total_files: 20
  per_lang: { en: 10, zh_cn: 5, zh_tw: 5 }
  seed: 42
  clip_seconds: { min: 4, max: 10 }
  sources:
    en: librispeech_test_clean
    zh_cn: aishell1_test
    zh_tw: common_voice_zh_TW

packetization:
  modes: [codec_frame, rtp_20ms]
  rtp_frame_ms: 20

loss:
  models:
    - name: iid
      loss_rates: [0.01, 0.03, 0.05, 0.10, 0.20]
    - name: gilbert_elliott
      avg_loss_rates: [0.03, 0.05, 0.10]
      avg_burst_lengths_packets: [2, 4, 6]   # 40–120 ms bursts at 20ms/packet
  trials_per_condition: 3

drop_policy:
  - random_drop
  - importance_drop:
      rvq_drop_last_codebooks: true          # EnCodec/Mimi-like
      ordered_streams_drop_detail_first: true # PAST-like / multi-head designs
      keep_time_invariant_codes: true        # if codec exposes them
      anchor_frames_for_single_stream: true  # e.g. keep every Nth packet

plc:
  enabled: true
  concealment_methods:
    - repeat_last
    - zero_fill
    - token_interp
  # optional next step:
  # - token_predictor_plc

metrics:
  required:
    - pesq_nb_moslqo
    - stoi
  optional:
    - si_sdr

runtime:
  measure_on:
    - cpu
    - gpu
  cpu_threads: [1, 4]
```

---

## 2) Data: build a tiny 20-file eval set

Agent implements `scripts/make_eval_set.py`:

* Pull from HF datasets (LibriSpeech + AISHELL + Common Voice zh-TW)
* Random sample with fixed seed
* Export `data/eval/{en,zh_cn,zh_tw}/*.wav`
* Write `data/eval/manifest.jsonl` with `{utt_id, lang, path, dur_s, sr}`

---

## 3) Implement codec wrappers (pretrained-only) + streaming check

Each codec gets `codecs/<name>.py` implementing:

* `load(pretrained_id_or_path)`
* `encode(wav, sr) -> tokens_or_bitstream, meta`
* `decode(tokens_or_bitstream, meta) -> wav_hat`
* `streaming_smoketest(chunk_ms)`:

  * encode/decode chunk-by-chunk
  * record **lookahead**, **internal buffering**, and **effective algorithmic latency**
  * mark `latency_ok = (latency_ms <= 120)`

**Where wrappers pull from**

* EnCodec: GitHub/Transformers support streaming encoder/decoder description. ([GitHub][1])
* AudioDec: repo + pretrained release artifacts. ([GitHub][2])
* HILCodec: ONNX weights included. ([GitHub][3])
* Mimi: HF model card says streaming encoder-decoder. ([Hugging Face][4])
* PAST: HF indicates streamable causal variant. ([Hugging Face][5])
* FocalCodec-Stream: HF causal checkpoints + preprint. ([Hugging Face][6])

---

## 4) Complexity + latency reporting (CPU + GPU)

For each codec (encoder and decoder separately):

* Params, weight size (FP16 + INT8 if quantized)
* **RTF** (CPU 1-thread, CPU 4-thread, GPU)
* **MAC/s → FLOPs/s** (FLOPs ≈ 2×MACs)
* `WMOPS_approx = FLOPs/s / 1e6` (clearly labeled “approx proxy”)

Outputs:

* `reports/complexity.csv`
* `reports/latency_streaming.csv`

---

## 5) Packet loss experiments (both packetizations)

For every candidate (no skipping), run:

**Packetization modes**

1. `codec_frame` (native codec frame grouping)
2. `rtp_20ms` (tokens grouped into 20ms payloads)

**Loss patterns**

* i.i.d. random
* **bursty** (Gilbert–Elliott) — typical in voice/IP networks; use G.1050-inspired burst modeling. ([arXiv][7])

**Drop policies**
A) random drop
B) importance-aware drop:

* RVQ-like codecs: drop higher layers first (base+enhancement)
* Single-stream: keep “anchor” packets first (spread losses)

**PLC / concealment**
Run each loss condition with:

* repeat_last
* zero_fill
* token_interp
  (+ optional learned token-predictor PLC later)

Outputs:

* reconstructed wavs (optional)
* `reports/metrics_raw.parquet` (per-utterance, per-condition)

---

## 6) Metrics (small but aligned)

Required:

* **PESQ NB MOS-LQO** (resample ref+deg to 8 kHz)
* **STOI**

Optional:

* SI-SDR

Outputs:

* `reports/metrics_summary.md` (your main decision sheet)
* `reports/robustness_curves/*.csv`

---

## 7) Final markdown tables you’ll pick from

Agent produces 3 markdown tables:

1. **No-loss leaderboard**

* `{codec, sr, bitrate, latency_ms, params, FLOPs/s, WMOPS_approx, RTF_cpu1, RTF_cpu4, RTF_gpu, PESQ_NB, STOI, status}`

2. **Robustness @ loss rates** (separate by iid vs burst, and by packetization)

* `{codec, loss_model, loss_rate, packetization, drop_policy, plc_method, PESQ_NB, STOI, ΔPESQ, ΔSTOI, status}`

3. **Importance-drop gain**

* `{codec, loss_model, packetization, loss_rate, PESQ_gain_vs_random, STOI_gain_vs_random}`



**Please generate a final demo pages for me to showcase the experiment results comparison. (you can refer to the demo pages of focalcodec)**
---

[1]: https://github.com/facebookresearch/encodec?utm_source=chatgpt.com "facebookresearch/encodec: State-of-the-art deep learning ..."
[2]: https://github.com/facebookresearch/AudioDec?utm_source=chatgpt.com "An Open-source Streaming High-fidelity Neural Audio Codec"
[3]: https://github.com/aask1357/hilcodec?utm_source=chatgpt.com "aask1357/hilcodec: High fidelity, lightweight, end-to- ..."
[4]: https://huggingface.co/kyutai/mimi?utm_source=chatgpt.com "kyutai/mimi"
[5]: https://huggingface.co/slprl/PAST?utm_source=chatgpt.com "slprl/PAST"
[6]: https://huggingface.co/lucadellalib/focalcodec_50hz_4k_causal?utm_source=chatgpt.com "lucadellalib/focalcodec_50hz_4k_causal"
[7]: https://arxiv.org/html/2509.16195v1?utm_source=chatgpt.com "Streaming Low-Bitrate Speech Coding via Causal Distillation"
