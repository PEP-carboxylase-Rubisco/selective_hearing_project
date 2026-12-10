"""Run the bounded-context rime editor on a WAV or a wired duplex device."""
import argparse
from collections import deque
import json
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import perf_counter, sleep

import numpy as np
from scipy.io import wavfile

from hearing.live_rime import LiveRime
from scripts.score_single_sentence import edit_distance, han
from scripts.syllable_rime_demo import open_model, recognize


def replay(engine, source, output, *, paced=False):
    rate, pcm = wavfile.read(source)
    if rate != engine.rate or pcm.dtype != np.int16 or pcm.ndim != 1 or not pcm.size:
        raise ValueError("Replay input must be mono PCM16 at the selected rate")
    x = pcm.astype(float)/32768
    padding = (-len(x)) % engine.hop + engine.hop
    chunks = np.pad(x, (0, padding)).reshape(-1, engine.hop)
    results, runtimes = [], []
    clock = perf_counter()
    for i, block in enumerate(chunks):
        if paced:
            sleep(max(0, clock + i*engine.block_seconds - perf_counter()))
        start = perf_counter()
        pair = engine.push(block)
        runtimes.append(perf_counter()-start)
        if pair is not None:
            results.append(pair)
    dry, additive = (np.concatenate(items)[:len(x)] for items in zip(*results))
    np.testing.assert_array_equal(x, dry)
    edited = dry + additive
    output.mkdir(parents=True, exist_ok=True)
    matched = x * np.linalg.norm(edited)/max(np.linalg.norm(x), 1e-12)
    for name, audio in (("01_dry", dry), ("02_additive", additive),
                        ("03_live_simulation", edited), ("04_level_matched", matched)):
        aligned = np.pad(audio, (engine.emit_delay, 0))
        wavfile.write(output / f"{name}.wav", rate, aligned.astype(np.float32))
    report = dict(**engine.stats, rate=rate, paced=paced, history_blocks=engine.history_blocks, block_ms=1000*engine.block_seconds,
                  scheduled_delay_ms=1000*engine.emit_delay/rate, compute_budget_ms=1000*engine.block_seconds,
                  max_block_compute_ms=1000*max(runtimes),
                  deadline_misses=sum(t > engine.block_seconds for t in runtimes),
                  rms_change_db=20*np.log10(max(np.linalg.norm(edited), 1e-12) /
                                             max(np.linalg.norm(x), 1e-12)))
    if hasattr(engine, "edited_share"):
        report["edited_share"] = engine.edited_share
    if rate == 16000:
        original = han(recognize(engine.model, dry).text)
        report["asr_reference"] = original
        report["asr"] = {}
        for name, audio in (("level_matched", matched), ("live_simulation", edited)):
            transcript = recognize(engine.model, audio).text
            report["asr"][name] = dict(text=transcript, edits=edit_distance(original, han(transcript)))
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def monitor(engine, input_device, output_device, output_gain, *, latency_report=None,
            low_device_latency=False):
    import sounddevice as sd

    # Keep device I/O independent of the recognizer. No dry audio bypass:
    # missed deadlines and device errors produce silence.
    block_size = engine.rate // 50
    blocks_per_hop = engine.hop // block_size
    delay_hops = engine.emit_delay // engine.hop
    incoming, outgoing = Queue(8), Queue(8)
    stop = Event()
    failures = []
    stats = {"missed_hops": 0, "input_drops": 0, "device_status_events": 0}
    capture = np.empty(engine.hop, dtype=np.float32)
    block_index = 0
    packet = None
    capture_adc = None
    observed_delays = deque(maxlen=4096)
    timing_count = 0
    bad_block_size = False

    def worker():
        last = -1
        last_adc = None
        try:
            while not stop.is_set():
                try:
                    index, audio, adc = incoming.get(timeout=.1)
                except Empty:
                    continue
                if index != last + 1:
                    engine.reset()
                    last_adc = None
                last = index
                pair = engine.push(audio)
                emitted_adc, last_adc = last_adc, adc
                if pair is not None:
                    dry, additive = pair
                    wave = np.clip(output_gain * (dry+additive), -.25, .25)
                    try:
                        outgoing.put_nowait((index-1, wave, emitted_adc))
                    except Full:
                        pass
        except Exception as exc:
            failures.append(exc)
            stop.set()

    pending = None

    def callback(indata, outdata, frames, timing, status):
        nonlocal block_index, packet, pending, bad_block_size, capture_adc, timing_count
        outdata.fill(0)
        if frames != block_size:
            bad_block_size = True
            stop.set()
            return
        if stop.is_set():
            return
        if status:
            stats["device_status_events"] += 1
        hop_index, offset = divmod(block_index, blocks_per_hop)
        lo = offset * block_size
        hi = lo + block_size
        if offset == 0:
            capture_adc = timing.inputBufferAdcTime if timing is not None else None
            if capture_adc is not None and (not isfinite(capture_adc) or capture_adc <= 0):
                capture_adc = None
        capture[lo:hi] = indata[:, 0]
        if hi == engine.hop:
            try:
                incoming.put_nowait((hop_index, capture.copy(), capture_adc))
            except Full:
                stats["input_drops"] += 1
        wanted = hop_index - delay_hops
        if offset == 0 and wanted >= 0:
            packet = None
            while pending is None or pending[0] < wanted:
                try:
                    pending = outgoing.get_nowait()
                except Empty:
                    pending = None
                    break
            if pending is not None and pending[0] == wanted:
                packet, adc = pending[1:]
                pending = None
                if adc is not None and timing is not None:
                    dac = timing.outputBufferDacTime
                    delay_ms = (dac - adc)*1000
                    if isfinite(delay_ms) and delay_ms > 0:
                        observed_delays.append(delay_ms)
                        timing_count += 1
            if packet is None:
                stats["missed_hops"] += 1
        if packet is not None:
            outdata[:] = packet[lo:hi, None]
        block_index += 1

    device_options = {"latency": "low"} if low_device_latency else {}
    reported_device_latency = None
    thread = Thread(target=worker, daemon=True)
    thread.start()
    try:
        with sd.Stream(samplerate=engine.rate, blocksize=block_size, channels=(1, 2),
                       dtype="float32", device=(input_device, output_device),
                       callback=callback, **device_options) as stream:
            reported_device_latency = stream.latency
            print(f"Running. Software buffer: {engine.emit_delay/engine.rate:.2f} s. Device latency: {stream.latency}. Ctrl+C to stop.")
            while not stop.wait(.25):
                if not stream.active:
                    raise RuntimeError("Audio device stopped")
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join(timeout=2)
        timings = dict(stats, rate=engine.rate,
                       scheduled_software_delay_ms=1000*engine.emit_delay/engine.rate,
                       portaudio_device_latency_s=reported_device_latency,
                       timestamped_hops=timing_count,
                       timestamp_samples_used=len(observed_delays),
                       adc_to_dac_p50_ms=None, adc_to_dac_p95_ms=None)
        if observed_delays:
            p50, p95 = np.percentile(list(observed_delays), [50, 95])
            timings.update(adc_to_dac_p50_ms=float(p50), adc_to_dac_p95_ms=float(p95))
        print(json.dumps(timings))
        if latency_report is not None:
            latency_report.parent.mkdir(parents=True, exist_ok=True)
            latency_report.write_text(json.dumps(timings, indent=2)+"\n")
    if bad_block_size:
        raise RuntimeError("Audio device returned an unexpected callback size")
    if failures:
        raise RuntimeError("Realtime worker failed") from failures[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--rate", type=int, default=48000, choices=(16000, 48000))
    parser.add_argument("--block-ms", type=int, choices=(80, 100, 120, 160, 200, 240, 320, 480, 720, 960), default=240)
    parser.add_argument("--history-blocks", type=int,
                        help="Number of previous audio blocks retained for recognition")
    parser.add_argument("--mode", choices=("rime", "hybrid"), default="rime")
    parser.add_argument("--edited-share", type=float, default=.35,
                        help="Maximum edited-rime weight in hybrid mode")
    parser.add_argument("--input-device", type=int)
    parser.add_argument("--output-device", type=int)
    parser.add_argument("--output-gain", type=float, default=.5)
    parser.add_argument("--latency-report", type=Path,
                        help="Save ADC-to-DAC timestamps and drop counts on exit")
    parser.add_argument("--low-device-latency", action="store_true",
                        help="Request low capture and playback buffers from PortAudio")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--paced", action="store_true", help="Replay at microphone speed")
    parser.add_argument("--out", type=Path, default=Path("results/live_rime"))
    args = parser.parse_args()
    if not 0 < args.output_gain <= 1:
        parser.error("--output-gain must be in (0, 1]")
    if args.history_blocks is not None and args.history_blocks < 1:
        parser.error("--history-blocks must be at least 1")
    model = open_model(args.model)
    if args.mode == "hybrid":
        from hearing.hybrid_mask import HybridMask
        engine = HybridMask(model, args.rate, args.block_ms,
                            edited_share=args.edited_share, history_blocks=args.history_blocks)
    else:
        engine = LiveRime(model, args.rate, args.block_ms, history_blocks=args.history_blocks)
    if args.replay:
        replay(engine, args.replay, args.out, paced=args.paced)
    else:
        monitor(engine, args.input_device, args.output_device, args.output_gain,
                latency_report=args.latency_report, low_device_latency=args.low_device_latency)


if __name__ == "__main__":
    main()
