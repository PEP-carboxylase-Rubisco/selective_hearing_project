"""Sample-clock alignment for a single digital monitor stream."""
import numpy as np


class AlignedPlayback:
    """Feed one block at a time; submit a competitor when its samples are ready.

    Capture and playback use one sample clock. Call submit before processing the
    block during which its waveform is available. A late event starts at the
    next unrendered sample, and is skipped when its cue window has passed.
    """

    def __init__(self, delay_samples):
        if not isinstance(delay_samples, int) or delay_samples < 0:
            raise ValueError("delay_samples must be a nonnegative integer")
        self.delay_samples = delay_samples
        self.clock = 0
        self.buffer = np.zeros(delay_samples)
        self.pending = []

    def submit(self, waveform, cue_start, cue_end):
        if not 0 <= cue_start <= self.clock or cue_end <= cue_start:
            raise ValueError("Cue times must use the capture sample clock")
        waveform = np.asarray(waveform, dtype=float)
        if waveform.ndim != 1 or not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError("Expected a finite nonempty mono waveform")
        nominal = cue_start + self.delay_samples
        start = max(nominal, self.clock)
        if start >= cue_end + self.delay_samples:
            return None
        # Limit overlapping synthetic speech and avoid growing a playback backlog.
        if self.pending and start < self.pending[-1][0] + len(self.pending[-1][1]):
            return None
        self.pending.append((start, waveform.copy()))
        return start - nominal

    def process(self, captured):
        captured = np.asarray(captured, dtype=float)
        if captured.ndim != 1:
            raise ValueError("Expected one mono block")
        joined = np.concatenate((self.buffer, captured))
        size = len(captured)
        delayed = joined[:size]
        self.buffer = joined[size:]
        competitor = np.zeros(size)
        end = self.clock + size
        for start, waveform in self.pending:
            first = max(start, self.clock)
            last = min(start + len(waveform), end)
            if first < last:
                competitor[first-self.clock:last-self.clock] += waveform[first-start:last-start]
        self.pending = [(start,waveform) for start,waveform in self.pending
                        if start + len(waveform) > end]
        self.clock = end
        return delayed, competitor
