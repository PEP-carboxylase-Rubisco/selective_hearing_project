"""Causal competition signal for a buffered digital speech monitor."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import hann


class SpeechMask:
    """Accept 10 ms blocks; emit aligned reference and additive signal.

    A 40 ms analysis frame gives 30 ms lookahead over the emitted block.
    The caller must route the delayed reference through the digital mixer.
    """

    def __init__(self, rate=16000):
        if rate != 16000:
            raise ValueError("Expected 16 kHz mono input")
        self.hop = rate // 100
        self.size = 4 * self.hop
        self.lookahead = self.size - self.hop
        self.frame = np.zeros(self.size)
        self.accum = np.zeros(self.size)
        self.window = np.sqrt(hann(self.size, sym=False))
        self.bins = np.fft.rfftfreq(self.size, 1 / rate)
        self.voiced = self.shift = 0.0

    def push(self, block):
        block = np.asarray(block, dtype=float)
        if block.shape != (self.hop,) or not np.isfinite(block).all():
            raise ValueError("Expected one finite 10 ms mono block")
        self.frame[:-self.hop] = self.frame[self.hop:]
        self.frame[-self.hop:] = block
        windowed = self.frame * self.window
        spectrum = np.fft.rfft(windowed)
        autocorr = np.correlate(windowed, windowed, mode="full")[self.size-1:]
        # Periodic vowel/rime regions and aperiodic initial consonants
        # get different spectral treatment.
        periodicity = np.max(autocorr[40:201]) / max(autocorr[0], 1e-12)
        self.voiced = .65 * self.voiced + .35 * np.clip((periodicity - .22) / .36, 0, 1)
        # Move the broad vowel spectral envelope without shifting harmonics.
        # This retains the input F0 contour and modifies formant cues.
        self.shift = .8 * self.shift + .2 * (.20 * self.voiced)
        envelope = gaussian_filter1d(np.log(np.abs(spectrum) + 1e-5), 5)
        warped = np.interp(self.bins / (1 + self.shift), self.bins, envelope)
        formant = np.exp(np.clip(warped - envelope, -1.6, 1.6))
        consonant = 1 / (1 + (self.bins / 2300)**4)
        shape = self.voiced * formant + (1 - self.voiced) * consonant
        # Invert the mid-band around 2 kHz, where many vowel formants
        # and consonant cues lie. Keep the low fundamental region intact.
        source = np.clip(100 - np.arange(len(spectrum)), 0, len(spectrum)-1)
        region = np.clip((self.bins-300)/200, 0, 1) * np.clip((3900-self.bins)/350, 0, 1)
        colored = spectrum * shape * (1-region) * np.where(self.bins > 450, .06, 1) + np.conj(spectrum[source]) * region
        colored *= np.where(self.bins < 450, .27, 1)
        rms_ratio = np.linalg.norm(spectrum) / max(np.linalg.norm(colored), 1e-12)
        changed = np.fft.irfft(colored * min(rms_ratio, 2), n=self.size)
        self.accum += changed * self.window / 2
        reference = self.frame[:self.hop].copy()
        masker = -reference + 0.18 * self.accum[:self.hop]
        self.accum[:-self.hop] = self.accum[self.hop:]
        self.accum[-self.hop:] = 0
        return reference, masker
