"""Blend streaming Mandarin rime edits with a soft prosody carrier."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

from hearing.live_rime import LiveRime
from hearing.stream_mask import ProsodyMask
from hearing.syllable_rime import RATE


class HybridMask(LiveRime):
    """Favor edited Mandarin syllables; use more carrier outside aligned edits."""

    def __init__(self, model, rate=RATE, block_ms=240, *, edited_share=.35, history_blocks=None):
        self.soft_filter = butter(2, 3200, fs=RATE, output="sos")
        super().__init__(model, rate, block_ms, history_blocks=history_blocks)
        if not 0 <= edited_share <= 1:
            raise ValueError("edited_share must be in [0, 1]")
        self.edited_share = edited_share
        self.fade = .5 - .5 * np.cos(np.pi * self.fade)
        self.stats["carrier_only_windows"] = 0

    def reset(self):
        super().reset()
        self.carrier_model = ProsodyMask(RATE)
        self.carrier_buffer = None
        self.carrier_filter_state = np.zeros((len(self.soft_filter), 2))

    def rolling_carrier(self, analysis):
        """Advance the oscillator only for audio that has arrived since the last window."""
        hop = round(self.block_seconds * RATE)
        fresh = analysis if self.carrier_buffer is None else analysis[-hop:]
        frames = fresh.reshape(-1, self.carrier_model.hop)
        samples = np.concatenate([dry + delta for dry, delta in
                                  map(self.carrier_model.push, frames)])
        samples, self.carrier_filter_state = sosfilt(
            self.soft_filter, samples, zi=self.carrier_filter_state)
        if self.carrier_buffer is None:
            self.carrier_buffer = samples
        else:
            self.carrier_buffer = np.concatenate((self.carrier_buffer[hop:], samples))
        # The 30 ms deferred tail is outside the emitted block. Do not
        # flush the oscillator with zeros between successive windows.
        delay = self.carrier_model.lookahead
        return np.pad(self.carrier_buffer[delay:], (0, delay))

    def combine(self, analysis, edited, audit, start_s, end_s):
        carrier = self.rolling_carrier(analysis)
        duration = len(analysis) / RATE
        # Use the whole aligned syllable to preserve its original onset when
        # its rime was edited. Fail toward the carrier in unaligned regions.
        coverage = np.zeros(len(analysis))
        for entry in audit:
            lo = round(np.clip(entry["start"], 0, duration) * RATE)
            hi = round(np.clip(entry["end"], 0, duration) * RATE)
            coverage[lo:hi] = 1.
        if not np.any(coverage[round(start_s*RATE):round(end_s*RATE)]):
            self.stats["carrier_only_windows"] += 1
        share = self.edited_share * gaussian_filter1d(coverage, .012 * RATE)
        # Match the two components roughly in each local energy envelope.
        # Bound the gain so weak, partly voiced blocks do not become bursts.
        carrier_rms = np.sqrt(np.maximum(uniform_filter1d(carrier**2, 640), 0))
        edited_rms = np.sqrt(np.maximum(uniform_filter1d(edited**2, 640), 0))
        log_gain = np.log(np.clip(edited_rms / np.maximum(carrier_rms, 1e-5), .55, 1.85))
        carrier *= np.exp(gaussian_filter1d(log_gain, .018 * RATE))
        return share * edited + (1-share) * carrier
