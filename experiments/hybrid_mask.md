# Mandarin rime and prosody hybrid

This experiment builds on the bounded-context microphone monitor. It operates on
one mono input, including an already extracted target track. Use the unchanged
speaker extraction stage upstream when supplying a selected speaker.

Each analysis window produces two signals. The Mandarin rime editor keeps the
input excitation and adjusts the spectral envelope at recognized syllables.
ProsodyMask synthesizes a carrier from estimated pitch and strength. A smooth
weight gives the rime-edited waveform up to 35% of the blend in aligned syllables.
Unaligned regions use the carrier, which is low-pass filtered at 3.2 kHz and
level-matched locally with bounded, smoothed gain. The oscillator phase and
filter state carry across windows. The 20 ms overlap now uses a raised-cosine
crossfade. See the [same-recording comparison](hybrid_softness_v2/REPORT.md).
Naturalness and residual intelligibility need independent listening tests.

## Run locally

Install numpy, scipy, sherpa-onnx, pypinyin and matplotlib. Install sounddevice
for microphone playback. Use the same Paraformer model directory as the
[live monitor](live_rime_monitor.md), containing model.int8.onnx and tokens.txt.

```bash
python -m scripts.live_rime_monitor MODEL_DIR --mode hybrid
python -m scripts.live_rime_monitor MODEL_DIR --mode hybrid --rate 16000 \
  --paced --replay input.wav --out results/hybrid
python -m scripts.plot_mask_waveforms results/hybrid/01_dry.wav \
  results/hybrid/02_additive.wav results/hybrid/03_live_simulation.wav \
  results/hybrid/waveforms.png
```

The replay expects a mono PCM16 WAV at the selected rate. The monitor receives
20 ms device blocks, processes 240 ms blocks by default, and schedules playback
720 ms after the corresponding input, plus device latency. See the [360 ms profile and device timestamp measurements](hybrid_latency/REPORT.md). It uses a fixed
rolling window and keeps processing while the microphone is open.

The plot uses the same time axis and normalized amplitude scale for all tracks.
The additive WAV is the processed signal minus aligned dry input in the digital
mix. In particular it includes a negative dry component. The combined output
is the listening version. For independent waveform comparison, use the
processed output and its level-matched dry control.

The waveform command also accepts aligned exports from the other modes and
supports SVG or PDF export by filename. Use --start and --end in seconds for
a detailed waveform view. It checks sample alignment and the sum before plotting.
