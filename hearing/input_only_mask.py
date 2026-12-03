"""Offline speech scrambling using exclusively the input waveform."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal.windows import tukey


def mask_input(wave, rate, *, seconds=0.24, seed=23):
    """Preserve forward speech grains and disrupt their original adjacency."""
    x = np.asarray(wave, dtype=np.float64)
    if x.ndim != 1 or not np.isfinite(x).all() or rate < 1000:
        raise ValueError("Expected finite mono audio at a sample rate of at least 1 kHz")
    if not 0.14 <= seconds <= 0.5:
        raise ValueError("Grain length must be between 0.14 and 0.50 seconds")
    if len(x) < round(rate * seconds * 2):
        return x.copy()
    energy = uniform_filter1d(x * x, round(rate * 0.012))
    active = np.flatnonzero(energy > max(energy.max() * 0.003, 1e-11))
    if len(active) < 2:
        return x.copy()
    start, end = int(active[0]), int(active[-1]) + 1
    step = round(seconds * rate)
    radius = round(0.035 * rate)
    cuts = [start]
    for center in range(start + step, end - step // 2, step):
        left = center - radius
        right = center + radius + 1
        distance = np.linspace(-1, 1, right - left)
        cost = energy[left:right] + 0.003 * energy.max() * distance**2
        cuts.append(left + int(np.argmin(cost)))
    cuts.append(end)
    grains = [x[a:b] for a, b in zip(cuts, cuts[1:])]
    if len(grains) < 2:
        return x.copy()

    rng = np.random.default_rng(seed)
    order = []
    for first in range(0, len(grains), 6):
        indices = np.arange(first, min(first + 6, len(grains)))
        candidates = [rng.permutation(indices) for _ in range(32)]
        previous = order[-1] if order else first - 1

        def cost(candidate):
            jumps = np.diff(candidate, prepend=previous)
            return (np.count_nonzero(jumps == 1),
                    np.count_nonzero(candidate == indices))

        order.extend(min(candidates, key=cost))
    # Use complementary gains so overlapping peaks cannot overshoot.
    # Distribute removed overlap among the original leading/trailing silence
    # by centering the rendered speech within the original active span.
    fade = min(round(0.019 * rate), min(map(len, grains)) // 3)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade))**2
    joined = np.empty(end - start - fade * (len(grains) - 1))
    first = grains[order[0]]
    joined[:len(first)] = first
    cursor = len(first)
    for index in order[1:]:
        grain = grains[index]
        joined[cursor-fade:cursor] *= 1 - ramp
        joined[cursor-fade:cursor] += grain[:fade] * ramp
        joined[cursor:cursor+len(grain)-fade] = grain[fade:]
        cursor += len(grain) - fade
    joined *= tukey(len(joined), alpha=2 * fade / (len(joined) - 1))
    offset = start + (end - start - len(joined)) // 2
    output = np.zeros_like(x)
    output[offset:offset+len(joined)] = joined
    return output
