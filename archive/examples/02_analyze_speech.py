from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft


audio_path = Path("data/raw/mandarin_01.wav")
sample_rate, audio = wavfile.read(audio_path)

if audio.ndim > 1:
    audio = audio.mean(axis=1)

if np.issubdtype(audio.dtype, np.integer):
    max_value = np.iinfo(audio.dtype).max
    audio = audio.astype(np.float32) / max_value
else:
    audio = audio.astype(np.float32)

time = np.arange(len(audio)) / sample_rate

rms = np.sqrt(np.mean(audio ** 2))
dbfs = 20 * np.log10(max(rms, 1e-8))

frequencies, times, spectrum = stft(
    audio,
    fs=sample_rate,
    window="hann",
    nperseg=512,
    noverlap=384,
)

magnitude_db = 20 * np.log10(
    np.maximum(np.abs(spectrum), 1e-8)
)

figure, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].plot(time, audio)
axes[0].set_title("Mandarin speech waveform")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Amplitude")

image = axes[1].pcolormesh(
    times,
    frequencies,
    magnitude_db,
    shading="gouraud",
    cmap="magma",
)

axes[1].set_ylim(0, 8000)
axes[1].set_title("Mandarin speech spectrogram")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Frequency (Hz)")

figure.colorbar(image, ax=axes[1], label="Magnitude (dB)")
figure.tight_layout()

output_path = Path("results/mandarin_01_analysis.png")
figure.savefig(output_path, dpi=160)

print(f"Sample rate: {sample_rate} Hz")
print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
print(f"RMS: {rms:.4f}")
print(f"RMS level: {dbfs:.2f} dBFS")
print(f"Figure saved to: {output_path}")