"""Run main's ProsodyMask directly on a mono microphone stream."""
import argparse
from time import perf_counter, sleep

import numpy as np
from scipy.signal import butter, sosfilt

from hearing.stream_mask import ProsodyMask


class Monitor:
    def __init__(self, rate):
        if rate not in (16000, 48000):
            raise ValueError("Expected a 16 or 48 kHz device")
        self.rate = rate
        self.factor = rate // 16000
        self.hop = rate // 100
        self.processor = ProsodyMask()
        self.filter = butter(6, 6900, fs=rate, output="sos")
        self.input_state = np.zeros((len(self.filter), 2))
        self.output_state = self.input_state.copy()

    def push(self, block):
        if self.factor != 1:
            block, self.input_state = sosfilt(self.filter, block, zi=self.input_state)
            block = block[::self.factor]
        dry, delta = self.processor.push(block)
        output = dry + delta
        if self.factor != 1:
            samples = np.zeros(self.hop)
            samples[::self.factor] = output * self.factor
            output, self.output_state = sosfilt(self.filter, samples, zi=self.output_state)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=int, choices=(16000, 48000), default=48000)
    parser.add_argument("--input-device", type=int)
    parser.add_argument("--output-device", type=int)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()
    import sounddevice as sd

    if args.list_devices:
        print(sd.query_devices())
        return
    engine = Monitor(args.rate)
    stats = dict(blocks=0, max_compute_ms=0., over_budget=0, device_status=0)
    errors = []

    def callback(indata, outdata, frames, _time, status):
        outdata.fill(0)
        started = perf_counter()
        if status:
            stats["device_status"] += 1
        try:
            if frames != engine.hop:
                raise ValueError("Device returned an unexpected block size")
            signal = engine.push(indata[:, 0])
            outdata[:] = np.clip(.5 * signal, -.25, .25)[:, None]
        except Exception as exc:
            errors.append(exc)
            raise sd.CallbackAbort from exc
        elapsed = (perf_counter()-started)*1000
        stats["blocks"] += 1
        stats["max_compute_ms"] = max(stats["max_compute_ms"], elapsed)
        stats["over_budget"] += int(elapsed > 10)

    try:
        with sd.Stream(samplerate=args.rate, blocksize=engine.hop, channels=(1, 2),
                       dtype="float32", device=(args.input_device, args.output_device),
                       callback=callback) as stream:
            print(f"Live processed monitor. Device latency: {stream.latency}s. Ctrl+C to stop.")
            while stream.active:
                sleep(.2)
    except KeyboardInterrupt:
        pass
    finally:
        print(stats)
    if errors:
        raise RuntimeError("Audio callback failed") from errors[0]


if __name__ == "__main__":
    main()
