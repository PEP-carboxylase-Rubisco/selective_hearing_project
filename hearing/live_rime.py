"""Bounded-context version of the Mandarin rime editor."""
from collections import deque

import numpy as np
from scipy.signal import resample_poly

from hearing.stream_mask import ArticulationMask
from hearing.syllable_rime import RATE, modify
from scripts.syllable_rime_demo import marks, recognize


class LiveRime:
    """Emit a centre block using a bounded history and one following block."""

    def __init__(self, model, rate=RATE, block_ms=240, history_blocks=None):
        if rate not in (RATE, 48000):
            raise ValueError("Use a 16 kHz or 48 kHz duplex device")
        if block_ms < 40 or block_ms % 20:
            raise ValueError("Block duration must be a multiple of 20 ms and at least 40 ms")
        if history_blocks is not None and history_blocks < 1:
            raise ValueError("Expected at least one history block")
        self.model = model
        self.rate = rate
        self.hop = rate * block_ms // 1000
        self.block_seconds = self.hop / rate
        self.emit_delay = 3 * self.hop
        self.history_blocks = history_blocks if history_blocks is not None else max(1, 720 // block_ms)
        self.history = deque(maxlen=self.history_blocks)
        self.reset()
        self.overlap = rate // 50
        self.fade = np.linspace(0., 1., self.overlap, endpoint=False)
        self.stats = {"windows": 0, "syllables_edited": 0, "fallback_windows": 0}

    def reset(self):
        self.history.clear()
        self.history.extend(np.zeros(self.hop) for _ in range(self.history_blocks))
        self.current = self.tail = None

    def push(self, incoming):
        """Read one hop and return (dry, additive) for the previous hop."""
        incoming = np.array(incoming, dtype=float, copy=True)
        if incoming.shape != (self.hop,) or not np.isfinite(incoming).all():
            raise ValueError("Expected one finite live audio hop")
        if self.current is None:
            self.current = incoming
            return None

        context = np.concatenate((*self.history, self.current, incoming))
        begin = self.history_blocks * self.hop
        end = begin + self.hop
        start_s, end_s = begin / self.rate, end / self.rate
        factor = self.rate // RATE
        analysis = resample_poly(context, 1, factor) if factor != 1 else context
        result = recognize(self.model, analysis)
        labels = marks(result, len(analysis)/RATE)
        edited, audit = modify(analysis, labels, strength=1, contrast=2, measured_templates=True)
        self.stats["windows"] += 1
        self.stats["syllables_edited"] += sum(start_s <= row["start"] < end_s for row in audit)
        edited = self.combine(analysis, edited, audit, start_s, end_s)
        if factor != 1:
            edited = resample_poly(edited, factor, 1)
        centre = edited[begin:end].copy()
        if self.tail is not None:
            centre[:self.overlap] = (
                self.fade * centre[:self.overlap] + (1-self.fade) * self.tail)
        self.tail = edited[end:end+self.overlap]
        dry = self.current
        self.history.append(dry)
        self.current = incoming
        return dry, centre - dry

    def combine(self, analysis, edited, audit, start_s, end_s):
        """Use the spectral fallback when no aligned edit covers the output."""
        if not any(row["rime_start"] < end_s and row["end"] > start_s for row in audit):
            # Avoid falling back to clearly recognizable attenuated speech
            # when the local aligner misses the central region.
            fallback = ArticulationMask(RATE)
            padded = np.pad(analysis, (0, fallback.lookahead))
            parts = [dry + add for dry, add in
                     map(fallback.push, padded.reshape(-1, fallback.hop))]
            edited = np.concatenate(parts)[fallback.lookahead:]
            self.stats["fallback_windows"] += 1
        return edited
