"""Bounded-context version of the Mandarin rime editor."""
import numpy as np
from scipy.signal import resample_poly

from hearing.stream_mask import ArticulationMask
from hearing.syllable_rime import RATE, modify
from scripts.syllable_rime_demo import marks, recognize


class LiveRime:
    """Emit a centre block using one previous and one following block only."""

    def __init__(self, model, rate=RATE, block_ms=480):
        if rate not in (RATE, 48000):
            raise ValueError("Use a 16 kHz or 48 kHz duplex device")
        self.model = model
        self.rate = rate
        self.hop = rate * block_ms // 1000
        self.block_seconds = self.hop / rate
        self.emit_delay = 3 * self.hop
        self.previous = np.zeros(self.hop)
        self.current = None
        self.tail = None
        self.overlap = rate // 50
        self.fade = np.linspace(0., 1., self.overlap, endpoint=False)
        self.stats = {"windows": 0, "syllables_edited": 0, "fallback_windows": 0}

    def push(self, incoming):
        """Read one hop and return (dry, additive) for the previous hop."""
        incoming = np.array(incoming, dtype=float, copy=True)
        if incoming.shape != (self.hop,) or not np.isfinite(incoming).all():
            raise ValueError("Expected one finite live audio hop")
        if self.current is None:
            self.current = incoming
            return None

        context = np.concatenate((self.previous, self.current, incoming))
        factor = self.rate // RATE
        analysis = resample_poly(context, 1, factor) if factor != 1 else context
        result = recognize(self.model, analysis)
        labels = marks(result, len(analysis)/RATE)
        edited, audit = modify(analysis, labels, strength=1, contrast=2, measured_templates=True)
        self.stats["windows"] += 1
        self.stats["syllables_edited"] += sum(self.block_seconds <= row["start"] < 2*self.block_seconds for row in audit)
        if not any(row["rime_start"] < 2*self.block_seconds and row["end"] > self.block_seconds for row in audit):
            # Avoid falling back to clearly recognizable attenuated speech
            # when the local aligner misses the central region.
            fallback = ArticulationMask(RATE)
            padded = np.pad(analysis, (0, fallback.lookahead))
            parts = [dry + add for dry, add in
                     map(fallback.push, padded.reshape(-1, fallback.hop))]
            edited = np.concatenate(parts)[fallback.lookahead:]
            self.stats["fallback_windows"] += 1
        if factor != 1:
            edited = resample_poly(edited, factor, 1)
        centre = edited[self.hop:2*self.hop].copy()
        if self.tail is not None:
            centre[:self.overlap] = (
                self.fade * centre[:self.overlap] + (1-self.fade) * self.tail)
        self.tail = edited[2*self.hop:2*self.hop+self.overlap]
        dry = self.current
        self.previous, self.current = self.current, incoming
        return dry, centre - dry
