"""Source-filter rime modification with externally supplied syllable timing."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft

from hearing.mandarin_phones import split_pinyin

RATE = 16000
# The replacement inventory uses simple nuclei that have broad Mandarin
# onset compatibility. Apical i after sibilants is deliberately excluded.
VOWELS = {
    "a": (740, 1330, 2500),
    "i": (300, 2250, 2950),
    "u": (330, 830, 2390),
    "e": (510, 1160, 2510),
    "v": (320, 1770, 2510),
}
PALATAL = {"j", "q", "x"}
APICAL = {"z", "c", "s", "zh", "ch", "sh", "r"}


def candidate_finals(initial):
    if initial in PALATAL:
        return ("i", "ia", "v")
    if initial in APICAL or initial in {"g", "k", "h", "f"}:
        return ("a", "e", "u") if initial != "f" else ("a", "u")
    if initial in {"b", "p", "m"}:
        return ("a", "i", "u")
    if initial in {"n", "l", ""}:
        return ("a", "i", "u", "v")
    return ("a", "i", "u", "e")


def nucleus(final):
    """Approximate the dominant spectral target of a Mandarin final."""
    if final.startswith(("ia", "ua")):
        return "a"
    for letter in final:
        if letter in VOWELS:
            return letter
    return "e"


def modify(wave, marks, *, strength=.95, gain=.22, seed=221, contrast=2.0, measured_templates=False):
    """Edit rimes in place and return processed waveform plus a per-phone audit.

    marks contains (start_s, end_s, numbered_pinyin). The caller owns latency
    and timestamp alignment. No donor waveform or speech synthesis is used.
    """
    if not 0 <= strength <= 1 or not 0 <= gain <= 1:
        raise ValueError("strength and gain must be in [0, 1]")
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite mono waveform")
    if len(x) < 640:
        return gain * x, []

    hz, times, spectrum = stft(x, fs=RATE, nperseg=640, noverlap=480)
    original = spectrum.copy()
    magnitude = abs(original)
    envelope = gaussian_filter1d(np.log(magnitude + 1e-7), 5, axis=0)
    low = np.linalg.norm(magnitude[(hz >= 150) & (hz < 2200)], axis=0)
    high = np.linalg.norm(magnitude[hz > 2600], axis=0)
    rng = np.random.default_rng(seed)
    units = []
    for start, end, token in marks:
        initial, final, tone = split_pinyin(token)
        frames = np.flatnonzero((times >= start) & (times < end))
        if len(frames) < 7:
            continue
        first_half = frames[:max(2, len(frames)//2)]
        voiced = first_half[(low[first_half] > .36 * low[frames].max()) &
                            (low[first_half] > 1.2 * high[first_half])]
        # Preserve the original consonant burst and aspiration. Start the
        # formant change at the first likely vowel frame.
        onset = int(voiced[0]) if len(voiced) else int(first_half[-1])
        if initial:
            onset = max(onset, int(frames[0]) + 2)
        part = frames[frames >= onset]
        if len(part) < 4:
            continue
        units.append((start, end, token, initial, final, tone, onset, part))
    audit = []
    for start, end, token, initial, final, tone, onset, part in units:
        current = nucleus(final)
        options = [choice for choice in candidate_finals(initial) if nucleus(choice) != current]
        if not options:
            continue
        # Prefer a distinctly different F1/F2 target, with bounded
        # variation across repeated occurrences of the same vowel.
        def separation(choice):
            distance = np.array(VOWELS[nucleus(choice)]) - VOWELS[current]
            return np.linalg.norm(distance[:2] / [300, 700])

        target = max(options, key=lambda choice: separation(choice) + rng.uniform(0, .55))
        positions = np.linspace(0, 1, len(part))
        target_hz = np.repeat(np.array(VOWELS[nucleus(target)])[:, None], len(part), axis=1)
        if target == "ia":
            target_hz = np.array(VOWELS["i"])[:, None] * (1-positions) + target_hz * positions
        resonances = np.exp(-.5*((hz[:, None, None]-target_hz[None, :, :]) /
                                  np.array([105, 165, 240])[None, :, None])**2)
        response = .035 + np.einsum("fbn,b->fn", resonances, [1., .86, .52])
        if measured_templates:
            examples = [(f, frames) for _, _, _, _, f, _, _, frames in units
                        if f == target]
            if examples:
                _, frame_ids = max(examples, key=lambda item: np.mean(low[item[1]]))
                measured = envelope[:, frame_ids]
                bins = np.linspace(0, len(frame_ids)-1, len(part))
                transferred = np.stack([np.interp(bins, np.arange(len(frame_ids)), row)
                                        for row in measured])
                transferred -= transferred.max(axis=0)
                response = .45 * response + .55 * np.exp(transferred)
        whitened = original[:, part] * np.exp(-envelope[:, part])
        # Raise the replacement filter's contrast while avoiding a
        # broadband low-pass. Normalization is per frame.
        colored = whitened * response**contrast
        # Keep pitch harmonics and a controlled amount of original brilliance.
        preserve = np.clip((hz - 3200)/1500, 0, 1) * .45
        prior = np.linalg.norm(original[:, part], axis=0)
        colored *= prior / np.maximum(np.linalg.norm(colored, axis=0), 1e-9)
        colored = (1-preserve[:, None])*colored + preserve[:, None]*original[:, part]
        colored *= (1 + .7 * np.clip((hz-2300)/950, 0, 1))[:, None]
        width = min(2, len(part)//2)
        transition = np.ones(len(part))
        fade = np.sin(np.linspace(.15, np.pi/2, width))**2
        transition[:width], transition[-width:] = fade, fade[::-1]
        spectrum[:, part] += strength * transition * (colored - original[:, part])
        audit.append(dict(start=float(start), rime_start=float(times[onset]), end=float(end),
                          original=token, initial=initial, source_final=final,
                          replacement_final=target, tone=tone))
    # Restore upper-band balance with a smooth shelf on the edited signal.
    # Do not add dry speech to add brightness.
    shelf = 1 + .55 * np.clip((hz - 2150) / 1450, 0, 1)
    result = istft(spectrum * shelf[:, None], fs=RATE, nperseg=640, noverlap=480)[1][:len(x)]
    return gain * result, audit
