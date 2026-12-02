"""生成双人混合语音，作为语音分离和人物频道的第一组实验数据。

用法：
    python archive/examples/04_make_mixture.py

需要准备：
    data/raw/speaker_A/001.wav
    data/raw/speaker_B/001.wav

如果没有录音，脚本会生成两个测试信号，方便先验证流程。
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MIX_DIR = PROJECT_ROOT / "data" / "mixtures"
SAMPLE_RATE = 16_000


def as_float(signal: np.ndarray) -> np.ndarray:
    if np.issubdtype(signal.dtype, np.integer):
        info = np.iinfo(signal.dtype)
        scale = max(abs(info.min), info.max)
        return signal.astype(np.float32) / scale
    return signal.astype(np.float32)


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal**2)) + 1e-12)


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    rate, signal = wavfile.read(path)
    signal = as_float(signal)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    return rate, signal


def resample_linear(signal: np.ndarray, source_rate: int) -> np.ndarray:
    if source_rate == SAMPLE_RATE:
        return signal
    old_time = np.arange(len(signal)) / source_rate
    new_length = round(len(signal) * SAMPLE_RATE / source_rate)
    new_time = np.arange(new_length) / SAMPLE_RATE
    return np.interp(new_time, old_time, signal).astype(np.float32)


def write_wav(path: Path, signal: np.ndarray) -> None:
    peak = np.max(np.abs(signal))
    if peak > 0.99:
        signal = signal / peak * 0.99
    wavfile.write(path, SAMPLE_RATE, np.int16(np.clip(signal, -1, 1) * 32767))


def demo_sources(duration: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    time = np.arange(0, duration, 1 / SAMPLE_RATE)
    envelope_a = 0.5 + 0.5 * np.sin(2 * np.pi * 1.2 * time)
    envelope_b = 0.5 + 0.5 * np.sin(2 * np.pi * 0.9 * time + 1.2)
    source_a = envelope_a * np.sin(2 * np.pi * 220 * time)
    source_b = envelope_b * np.sin(2 * np.pi * 330 * time)
    return source_a.astype(np.float32), source_b.astype(np.float32)


def load_first_speaker_clip(folder: Path) -> np.ndarray | None:
    files = sorted(folder.glob("*.wav"))
    if not files:
        return None
    rate, signal = read_mono(files[0])
    return resample_linear(signal, rate)


def main() -> None:
    source_a = load_first_speaker_clip(RAW_DIR / "speaker_A")
    source_b = load_first_speaker_clip(RAW_DIR / "speaker_B")

    if source_a is None or source_b is None:
        print("未找到两位说话人的 WAV，先生成测试信号。")
        source_a, source_b = demo_sources()
    else:
        length = min(len(source_a), len(source_b))
        source_a = source_a[:length]
        source_b = source_b[:length]

    source_a = source_a / max(rms(source_a), 1e-12) * 0.1
    source_b = source_b / max(rms(source_b), 1e-12) * 0.1
    mixture = source_a + source_b

    MIX_DIR.mkdir(parents=True, exist_ok=True)
    write_wav(MIX_DIR / "source_A_reference.wav", source_a)
    write_wav(MIX_DIR / "source_B_reference.wav", source_b)
    write_wav(MIX_DIR / "mix_A_B_0dB.wav", mixture)

    print(f"输出目录：{MIX_DIR}")
    print(f"采样率：{SAMPLE_RATE} Hz")
    print(f"时长：{len(mixture) / SAMPLE_RATE:.2f} 秒")
    print("已保存 A、B 参考语音和 A+B 混合语音。")


if __name__ == "__main__":
    main()
