# Live rime monitor

This prototype renders one mono microphone feed to a stereo wired output.
It uses a local Paraformer model for timing and pypinyin for syllable labels.
NumPy and SciPy transform the input waveform. No network service is needed once
the package dependencies and model files are installed.

Install the dependencies in the project environment:

```bash
python -m pip install numpy scipy sherpa-onnx pypinyin sounddevice
```

Use a model directory containing `model.int8.onnx` and `tokens.txt` from
`sherpa-onnx-paraformer-zh-2023-09-14` (the same local model as the offline
syllable demo). List PortAudio devices with `python -m sounddevice`.
Select a 48 kHz microphone and wired headphone output. Allow microphone access
in macOS if prompted. Start with low system output volume.

```bash
python -m scripts.live_rime_monitor results/models/sherpa-onnx-paraformer-zh-2023-09-14 \
  --input-device INPUT_ID --output-device OUTPUT_ID
```

A 20 ms device callback collects input and plays scheduled output. The worker
analyses three history blocks, the output block and one following block. Default
analysis window: 1.20 s. Lookahead beyond the end of the output block: 240 ms.
Software playback delay: 720 ms, plus capture and playback device latency.
Late packets yield silence. The monitor reports missed hops, dropped input and
device status events on exit. The callback sends the digital sum only.

For reproducible WAV replay of the exact same processing engine:

```bash
python -m scripts.live_rime_monitor results/models/sherpa-onnx-paraformer-zh-2023-09-14 \
  --rate 16000 --paced --replay "01_single_original(5).wav" --out results/live_rime
```

The additive signal is the processed waveform minus the delayed dry waveform.
The demo exports the digital sum and an equal-RMS dry control. Timing reports
measure algorithm compute on replay and exclude the physical audio device.
When no edit intersects a block, the engine falls back to the source-excitation
filter. Some recognizable syllables can survive in either path.

This is a digitally mediated listening path. Direct acoustic leakage around
the headphones remains audible. An open ear or a delayed replica played in a
room cannot be expected to cancel the real sound. Acoustic cancellation would
require a separate low-latency control path and measurements of the ear-side
sound field. This entry point handles the whole microphone channel and has no
live speaker separation.
