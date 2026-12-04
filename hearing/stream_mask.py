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


class ProsodyMask:
    """Generate pseudophone-like sound from streaming pitch and energy cues."""

    # Broad vowel-like resonances. These are synthesis targets, not
    # inferred labels or a claim about specific Mandarin confusions.
    vowels = np.array([[330, 2200, 2950], [730, 1250, 2650],
                       [430, 950, 2450], [550, 1750, 2700],
                       [300, 760, 2300], [450, 2050, 2800]])

    def __init__(self, rate=16000):
        if rate != 16000:
            raise ValueError("Expected 16 kHz mono input")
        self.rate = rate
        self.hop = rate // 100
        self.lookahead = 3 * self.hop
        self.frame = np.zeros(4 * self.hop)
        self.window = hann(len(self.frame), sym=False)
        self.harmonics = np.arange(1, 31)
        self.phase = 0.0
        self.pitch = 150.0
        self.amplitude = 0.0
        self.pulse = np.linspace(0, 1, self.hop, endpoint=False)
        self.weights = np.zeros(len(self.harmonics))
        self.position = 0
        self.noise_window = np.fft.rfftfreq(self.hop, 1 / rate)
        self.noise_window = np.exp(-.5 * ((self.noise_window - 2100) / 720)**2)

    def push(self, block):
        block = np.asarray(block, dtype=float)
        if block.shape != (self.hop,) or not np.isfinite(block).all():
            raise ValueError("Expected one finite 10 ms mono block")
        self.frame[:-self.hop] = self.frame[self.hop:]
        self.frame[-self.hop:] = block
        reference = self.frame[:self.hop].copy()
        analysis = self.frame * self.window
        ac = np.correlate(analysis, analysis, mode="full")[len(analysis)-1:]
        local = np.flatnonzero((ac[44:218] >= ac[43:217]) &
                               (ac[44:218] > ac[45:219])) + 44
        peak = float(ac[local].max(initial=0))
        candidates = local[ac[local] >= .90 * peak]
        periodicity = peak / max(ac[0], 1e-12)
        voice = np.clip((periodicity - .30) / .32, 0, 1)
        new_pitch = .83 * self.pitch + .17 * self.rate / candidates[0] if voice > 0 and candidates.size else self.pitch
        # Traverse independent vowel targets continuously while retaining the
        # coarse F0 contour. A separate, softer fricative-like path uses input.
        index, elapsed = divmod(self.position, 15)
        blend = .5 - .5 * np.cos(np.pi * min(elapsed / 10, 1))
        center = ((1-blend) * self.vowels[(index-1) % len(self.vowels)] +
                  blend * self.vowels[index % len(self.vowels)])
        freq = self.harmonics * new_pitch
        resonances = np.exp(-.5 * ((freq[:, None] - center) / [180, 220, 300])**2)
        weights = (resonances @ [1, .65, .45] + .06) / np.sqrt(self.harmonics)
        weights *= np.clip((5000-freq) / 600, 0, 1)
        weights *= voice / max(np.linalg.norm(weights), 1e-12)
        phase = self.phase + 2*np.pi * np.cumsum(
            self.pitch + (new_pitch-self.pitch) * self.pulse) / self.rate
        harmonic = np.sum(np.sin(phase[:, None] * self.harmonics) *
                          (self.weights + self.pulse[:, None] * (weights-self.weights)), axis=1)
        noise = np.fft.irfft(np.fft.rfft(reference) * self.noise_window)
        noise *= np.sin(np.pi*self.pulse)**2
        level = np.sqrt(np.mean(reference**2))
        amplitude = .3 * level + .7 * self.amplitude
        carrier = .23 * harmonic * (self.amplitude + self.pulse * (amplitude-self.amplitude))
        carrier += .075 * (1-voice) * noise
        self.position += 1
        self.amplitude, self.weights, self.pitch = amplitude, weights, new_pitch
        self.phase = phase[-1] % (2*np.pi)
        return reference, carrier - reference


class RimeMask:
    """Warp the input spectral envelope while preserving timing and excitation."""

    def __init__(self, rate=16000):
        if rate != 16000:
            raise ValueError("Expected 16 kHz mono input")
        self.hop = rate // 100
        self.size = self.hop * 4
        self.lookahead = self.size - self.hop
        self.frame = np.zeros(self.size)
        self.accum = np.zeros(self.size)
        self.window = np.sqrt(hann(self.size, sym=False))
        self.bins = np.fft.rfftfreq(self.size, 1 / rate)
        self.voiced = 0.0

    def push(self, block):
        block = np.asarray(block, dtype=float)
        if block.shape != (self.hop,) or not np.isfinite(block).all():
            raise ValueError("Expected one finite 10 ms mono block")
        self.frame[:-self.hop] = self.frame[self.hop:]
        self.frame[-self.hop:] = block
        windowed = self.frame * self.window
        spectrum = np.fft.rfft(windowed)
        magnitude = np.abs(spectrum)
        envelope = gaussian_filter1d(np.log(magnitude + 1e-5), 5)
        corr = np.correlate(windowed, windowed, mode="full")[self.size-1:]
        periodicity = np.max(corr[44:219]) / max(corr[0], 1e-12)
        self.voiced = .55 * self.voiced + .45 * np.clip((periodicity-.22)/.32, 0, 1)
        # Bend the F1/F2 regions in opposite directions; preserve the
        # harmonic positions and gradually remove the warp above 4 kHz.
        source = np.interp(self.bins, [0, 240, 620, 1450, 2400, 4000, 8000],
                          [0, 240, 415, 1880, 2780, 4000, 8000])
        warped = np.interp(source, self.bins, envelope)
        rime = np.clip(1.8 * (warped - envelope), -2.8, 2.8)
        initial = -.95 * np.exp(-.5 * ((self.bins - 4350) / 1450)**2)
        colored = spectrum * np.exp(self.voiced * rime + (1-self.voiced) * initial)
        level = np.linalg.norm(spectrum) / max(np.linalg.norm(colored), 1e-12)
        changed = np.fft.irfft(colored * min(level, 3), n=self.size)
        self.accum += changed * self.window / 2
        reference = self.frame[:self.hop].copy()
        additive = .145 * self.accum[:self.hop] - reference
        self.accum[:-self.hop] = self.accum[self.hop:]
        self.accum[-self.hop:] = 0
        return reference, additive


class ArticulationMask(RimeMask):
    """Keep the input excitation and change its resonant envelope continuously."""

    nuclei = np.array([[730, 1310, 2520], [315, 2200, 2920],
                      [490, 890, 2550], [585, 1730, 2590],
                      [330, 890, 2360], [415, 2070, 2710]])

    def __init__(self, rate=16000, *, strength=1.0):
        super().__init__(rate)
        self.strength = strength
        self.index = 0
        self.age = 0
        self.loudness = 0.0
        self.trend = 0.0
        self.source_envelope = None
        self.rng = np.random.default_rng(89)
        self.destination = self.nuclei[0].copy()

    def push(self, block):
        block = np.asarray(block, dtype=float)
        if block.shape != (self.hop,) or not np.isfinite(block).all():
            raise ValueError("Expected one finite 10 ms mono block")
        self.frame[:-self.hop] = self.frame[self.hop:]
        self.frame[-self.hop:] = block
        windowed = self.frame * self.window
        spectrum = np.fft.rfft(windowed)
        energy = np.linalg.norm(spectrum)
        autocorr = np.correlate(windowed, windowed, mode="full")[self.size-1:]
        periodicity = np.max(autocorr[44:219]) / max(autocorr[0], 1e-12)
        self.voiced = .6 * self.voiced + .4 * np.clip((periodicity-.24)/.34, 0, 1)
        # Advance at an energy rise or after a prolonged vowel. The original
        # F0 and pronunciation timing are carried by the original excitation.
        delta = energy - self.loudness
        if self.age >= 21 or (self.age >= 10 and delta > .22*self.loudness and self.trend <= 0):
            self.index = (self.index + int(self.rng.integers(1, len(self.nuclei)))) % len(self.nuclei)
            self.age = 0
        self.age += 1
        self.trend = delta
        self.loudness = .78*self.loudness + .22*energy
        self.destination = .73*self.destination + .27*self.nuclei[self.index]

        log_magnitude = np.log(np.abs(spectrum) + 1e-5)
        envelope = gaussian_filter1d(log_magnitude, 5)
        if self.source_envelope is None:
            self.source_envelope = envelope
        self.source_envelope = .25*self.source_envelope + .75*envelope
        excitation = spectrum * np.exp(-self.source_envelope)
        vowel = np.exp(-.5*((self.bins[:, None] - self.destination)/[145, 180, 250])**2)
        vowel = vowel @ [1, .68, .35] + .055
        fricative = .18 + .55*np.exp(-.5*((self.bins-2900)/1150)**2)
        shape = self.voiced*vowel + (1-self.voiced)*fricative
        shape *= np.clip((6500-self.bins)/1600, .02, 1)
        edited = excitation * shape
        edited *= energy / max(np.linalg.norm(edited), 1e-12)
        colored = (1-self.strength)*spectrum + self.strength*edited
        self.accum += np.fft.irfft(colored, n=self.size) * self.window / 2

        reference = self.frame[:self.hop].copy()
        additive = .17*self.accum[:self.hop] - reference
        self.accum[:-self.hop] = self.accum[self.hop:]
        self.accum[-self.hop:] = 0
        return reference, additive
