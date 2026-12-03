"""Replace labeled Mandarin syllables using speech from the same speaker."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from .native_mandarin import RATE, suppress


@dataclass(frozen=True)
class Syllable:
    start: int
    stop: int
    char: str
    initial: str
    final: str
    pitch: tuple[float, float, float]


def energy(wave, seconds):
    """Smoothed amplitude envelope, with safe handling of floating point drift."""
    return np.sqrt(np.maximum(uniform_filter1d(wave**2, round(seconds*RATE)), 0))


def syllables(wave, tokens, timestamps):
    """Map ASR characters to approximate syllables and measure their voicing."""
    import parselmouth
    from pypinyin import Style, lazy_pinyin

    if len(wave) < .1*RATE:
        return []
    power = energy(wave, .012)
    marks = []
    for token, time in zip(tokens, timestamps):
        sample = round(time*RATE)
        lo, hi = max(0, sample-192), min(len(wave), sample+193)
        if lo < hi:
            cost = power[lo:hi] + .15*power[min(max(sample, 0), len(wave)-1)]*abs(np.arange(lo, hi)-sample)/192
            marks.append((lo+int(np.argmin(cost)), token))
    text = "".join(label if len(label) == 1 and "\u4e00" <= label <= "\u9fff" else " "
                   for _, label in marks)
    initials = lazy_pinyin(text, style=Style.INITIALS, strict=True, errors=lambda s: list(s))
    finals = lazy_pinyin(text, style=Style.FINALS, strict=True, errors=lambda s: list(s))
    pitch = parselmouth.Sound(wave, RATE).to_pitch(time_step=.010, pitch_floor=70, pitch_ceiling=520)
    f0, times = pitch.selected_array["frequency"], pitch.xs()*RATE
    units = []
    next_marks = [start for start, _ in marks[1:]] + [len(wave)]
    for i, ((start, _), next_start) in enumerate(zip(marks, next_marks)):
        if text[i] == " " or next_start-start < .065*RATE or not finals[i]:
            continue
        stop = min(next_start, start+round(.50*RATE))
        local = power[start:stop]
        active = np.flatnonzero(local >= max(.001, np.max(local)*.13))
        if not len(active):
            continue
        stop = min(stop, start+int(active[-1])+round(.012*RATE))
        if stop-start < .065*RATE:
            continue
        voiced = f0[(times >= start) & (times < stop) & (f0 > 0)]
        contour = (tuple(map(float, (np.median(voiced[:3]), np.median(voiced), np.median(voiced[-3:]))))
                   if voiced.size else (0., 0., 0.))
        units.append(Syllable(start, stop, text[i], initials[i], finals[i], contour))
    return units


def pitch_gap(a, b):
    return abs(np.log2(a/b)) if a and b else .18


def choose_units(slots, recordings, seed):
    """Pick legal donor syllables using duration and pitch-continuity costs."""
    relatives = {(a.char, b.char) for _, units in recordings for a, b in zip(units, units[1:])}
    bank = [(wave, item) for wave, units in recordings for item in units
            if .10*RATE <= item.stop-item.start <= .42*RATE]
    if not bank:
        raise ValueError("No eligible Mandarin donors")
    rng = np.random.default_rng(seed)
    previous = None
    recent = deque(maxlen=4)
    usage = Counter()
    for slot in slots:
        duration = slot.stop-slot.start
        legal = [(wave, donor) for wave, donor in bank
                 if donor.initial != slot.initial and donor.final != slot.final
                 and (previous is None or (donor.char != previous.char
                      and (previous.char, donor.char) not in relatives))]
        if not legal:
            # Never reinsert an unchanged syllable when the bank has no match.
            previous = None
            continue
        def cost(pair):
            donor = pair[1]
            ratio = duration/(donor.stop-donor.start)
            return (2.5*abs(np.log(ratio)) + 1.25*pitch_gap(slot.pitch[1], donor.pitch[1])
                    + (1.05*pitch_gap(previous.pitch[2], donor.pitch[0]) if previous else 0)
                    + .65*(donor.char in recent) + .08*usage[donor.char]
                    + rng.uniform(0, .52))
        wave, donor = min(legal, key=cost)
        yield slot, wave, donor
        previous = donor
        recent.append(donor.char)
        usage[donor.char] += 1


def resize(wave, size):
    """Use Praat TD-PSOLA with a limited duration change."""
    import parselmouth
    from parselmouth.praat import call

    ratio = float(np.clip(size/len(wave), .75, 1.30))
    if abs(ratio-1) > .04:
        try:
            wave = call(parselmouth.Sound(wave, RATE), "Lengthen (overlap-add)",
                        70, 520, ratio).values[0]
        except parselmouth.PraatError:
            pass
    return wave[:size]


def resynthesize(target, slots, recordings, seed):
    """Place forward donor syllables in the original timing, with smooth joins."""
    carrier = np.zeros_like(target)
    boundaries = round(.006*RATE)
    target_level = energy(target, .070)
    selected = []
    for slot, wave, donor in choose_units(slots, recordings, seed):
        # Use up to one fade region of overlap per contiguous boundary.
        size = min(slot.stop-slot.start+boundaries, len(target)-slot.start)
        unit = resize(wave[donor.start:donor.stop], size).copy()
        if len(unit) < 2*boundaries:
            continue
        scale = float(np.clip(np.median(target_level[slot.start:slot.stop]) /
                              max(np.sqrt(np.mean(unit**2)), .001), .08, 4.))
        fade = np.sin(np.linspace(0, np.pi/2, boundaries))**2
        unit[:boundaries] *= fade
        unit[-boundaries:] *= fade[::-1]
        carrier[slot.start:slot.start+len(unit)] += scale*unit
        selected.append(dict(sample=slot.start, original=slot.char, replacement=donor.char,
            original_initial=slot.initial, replacement_initial=donor.initial,
            original_final=slot.final, replacement_final=donor.final))
    return carrier, selected


def control(mix, target, others, carrier, *, boost_db=3.0):
    """Suppress the selected stream and boost only confidently retained frames."""
    residual, _, selected = suppress(mix, target, others, dominance_gain=.45)
    keep = sum(others)
    target_power = energy(target, .065)**2
    keep_power = sum(energy(track, .065)**2 for track in others)
    confidence = keep_power/(keep_power+target_power+1e-12)
    envelope = gaussian_filter1d(np.clip((confidence-.55)/.35, 0, 1), round(.014*RATE))
    boosted = residual + (10**(boost_db/20)-1)*envelope*keep
    replacement = .58*selected*carrier
    return boosted+replacement, residual+replacement, boosted
