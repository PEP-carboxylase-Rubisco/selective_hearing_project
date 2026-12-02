"""模拟人物频道控制。

这个脚本使用已知的 A、B 参考语音模拟分离结果，验证频道增益控制。
后续接入语音分离模型后，只需要把输入文件替换成模型输出即可。
"""

from pathlib import Path

import numpy as np
from scipy.io import wavfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIX_DIR = PROJECT_ROOT / "data" / "mixtures"
RESULTS_DIR = PROJECT_ROOT / "results" / "channels"


def read_float(path: Path) -> tuple[int, np.ndarray]:
    rate, signal = wavfile.read(path)
    if np.issubdtype(signal.dtype, np.integer):
        info = np.iinfo(signal.dtype)
        signal = signal.astype(np.float32) / max(abs(info.min), info.max)
    else:
        signal = signal.astype(np.float32)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    return rate, signal


def write_wav(path: Path, rate: int, signal: np.ndarray) -> None:
    peak = np.max(np.abs(signal))
    if peak > 0.99:
        signal = signal / peak * 0.99
    wavfile.write(path, rate, np.int16(np.clip(signal, -1, 1) * 32767))


def main() -> None:
    rate_a, channel_a = read_float(MIX_DIR / "source_A_reference.wav")
    rate_b, channel_b = read_float(MIX_DIR / "source_B_reference.wav")
    if rate_a != rate_b:
        raise ValueError("A 和 B 的采样率不一致")

    length = min(len(channel_a), len(channel_b))
    channel_a = channel_a[:length]
    channel_b = channel_b[:length]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for gain_b in (1.0, 0.3, 0.0):
        output = channel_a + gain_b * channel_b
        output_path = RESULTS_DIR / f"channel_A_full_B_{gain_b:.1f}.wav"
        write_wav(output_path, rate_a, output)
        print(f"B 频道增益 {gain_b:.1f}：{output_path}")


if __name__ == "__main__":
    main()
