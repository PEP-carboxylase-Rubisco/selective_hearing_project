from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft


sample_rate = 16_000
duration = 3.0

time = np.arange(0, duration, 1 / sample_rate)

envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 1.2 * time)

signal = envelope * (
    0.55 * np.sin(2 * np.pi * 220 * time)
    + 0.25 * np.sin(2 * np.pi * 440 * time)
)

signal = signal / np.max(np.abs(signal)) * 0.8

project_root = Path(__file__).resolve().parents[2]
results_dir = project_root / "results"
results_dir.mkdir(exist_ok=True)

audio_path = results_dir / "test_signal.wav"
wavfile.write(
    audio_path,
    sample_rate,
    np.int16(signal * 32767),
)

frequencies, times, spectrum = stft(
    signal,
    fs=sample_rate,
    window="hann",
    nperseg=512,
    noverlap=384,
)

figure, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].plot(time, signal)
axes[0].set_title("Waveform")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")

magnitude_db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-8))

image = axes[1].pcolormesh(
    times,
    frequencies,
    magnitude_db,
    shading="gouraud",
    cmap="magma",
)

axes[1].set_ylim(0, 2000)
axes[1].set_title("Spectrogram")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Frequency (Hz)")

figure.colorbar(image, ax=axes[1], label="Magnitude (dB)")
figure.tight_layout()

figure_path = results_dir / "test_signal_overview.png"
figure.savefig(figure_path, dpi=160)

print(f"Audio saved to: {audio_path}")
print(f"Figure saved to: {figure_path}")