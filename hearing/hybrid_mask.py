"""Blend streaming Mandarin rime edits with a soft prosody carrier."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

from hearing.live_rime import LiveRime
from hearing.stream_mask import ProsodyMask
from hearing.syllable_rime import RATE


class HybridMask(LiveRime):
    """Favor edited Mandarin syllables; use more carrier outside aligned edits."""

    def __init__(self, model, rate=RATE, block_ms=240, *, edited_share=.35):
        super().__init__(model, rate, block_ms)
        if not 0 <= edited_share <= 1:
            raise ValueError("edited_share must be in [0, 1]")
        self.edited_share = edited_share
        self.soft_filter = butter(2, 3400, fs=RATE, output="sos")
        self.stats["carrier_only_windows"] = 0

    def combine(self, analysis, edited, audit, start_s, end_s):
        carrier_model = ProsodyMask(RATE)
        padded = np.pad(analysis, (0, carrier_model.lookahead))
        blocks = padded.reshape(-1, carrier_model.hop)
        carrier = np.concatenate([dry + delta for dry, delta
                                  in map(carrier_model.push, blocks)])
        carrier = sosfilt(self.soft_filter, carrier[carrier_model.lookahead:])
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
        carrier *= np.clip(edited_rms / np.maximum(carrier_rms, 1e-5), .5, 2.)
        return share * edited + (1-share) * carrier
