"""Resynthesize a target with intact Mandarin syllables from its enrollment."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

RATE = 16000


def syllable_units(wave, timestamps, tokens):
    """Extract natural forward-played units at approximate ASR boundaries."""
    positions = np.rint(np.asarray(timestamps)*RATE).astype(int)
    power = uniform_filter1d(wave.astype(float)**2, round(.012*RATE))
    radius = round(.014*RATE)
    refined = []
    for n in positions:
        lo = max(0, n-radius)
        hi = min(len(wave), n+radius+1)
        refined.append(lo+int(np.argmin(power[lo:hi])) if lo < hi else n)
    units = []
    for start, end, label in zip(refined, refined[1:], tokens):
        duration = (end-start)/RATE
        if not (len(label) == 1 and "\u4e00" <= label <= "\u9fff"
                and .095 <= duration <= .49 and 0 <= start < end <= len(wave)):
            continue
        unit = wave[start:end].astype(float, copy=True)
        rms = np.sqrt(np.mean(unit**2))
        if rms >= .004:
            units.append((label, unit/max(rms, .012)))
    return units


def speech_texture(banks, length, seed):
    """Reorder intact units with short joins and no original adjacent pairs."""
    units = [unit for bank in banks for unit in bank]
    available = {char for char, _ in units}
    if len(available) < 8:
        raise ValueError("Enrollment needs at least eight different syllable labels")
    adjacent = {(a[0], b[0]) for bank in banks for a, b in zip(bank, bank[1:])}
    allowed = {char: [i for i, (label, _) in enumerate(units)
                      if label != char and (char, label) not in adjacent]
               for char in available}
    if any(not options for options in allowed.values()):
        raise ValueError("Enrollment has too few nonadjacent transitions")
    rng = np.random.default_rng(seed)
    fade = round(.008*RATE)
    ramp = np.sin(np.linspace(0, np.pi/2, fade))**2
    carrier = np.zeros(length+max(len(x) for _, x in units))
    position, previous = 0, None
    while position < length:
        choices = allowed[previous] if previous is not None else range(len(units))
        index = int(rng.choice(choices))
        previous, source = units[index]
        unit = source*float(rng.uniform(.72, 1.0))
        unit[:fade] *= ramp
        unit[-fade:] *= 1-ramp
        carrier[position:position+len(unit)] += unit
        position += len(unit)-fade
    return carrier[:length]


def suppress(mixture, target, others, *, dominance_gain=0.0):
    """Subtract an estimated track and optionally attenuate target-dominant residual."""
    size = round(.064*RATE)
    power = np.maximum(uniform_filter1d(target**2, size), 0)
    background = sum(np.maximum(uniform_filter1d(x**2, size), 0) for x in others)
    ratio = power/(power+background+1e-12)
    dominant = gaussian_filter1d(np.clip((ratio-.53)/.39, 0, 1), round(.012*RATE))
    return (mixture-target)*(1-dominance_gain*dominant), np.sqrt(power), dominant


def replace(mixture, target, others, banks, *, seed, dominance_gain=0.0):
    """Insert syllables at the selected track's rhythm, below its original RMS."""
    residual, energy, dominant = suppress(mixture, target, others, dominance_gain=dominance_gain)
    peak = np.percentile(energy, 97)
    activity = np.clip((energy/max(peak, 1e-12)-.04)/.18, 0, 1)
    envelope = gaussian_filter1d(energy*activity*dominant, round(.020*RATE))
    carrier = speech_texture(banks, len(target), seed)
    return residual+.46*envelope*carrier
