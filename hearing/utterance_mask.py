"""Replace a digital speech turn with time-scrambled speech at matched RMS."""
import numpy as np


def scramble_turn(signal, rate, rng):
    """Reverse and permute short grains, with overlap-add across joins.

    Grain lengths are below typical syllable duration. The full speech turn
    is replaced, so intervening words cannot carry through the dry track.
    """
    grain = round(.060 * rate)
    hop = grain // 2
    length = len(signal)
    if length < grain:
        return np.zeros_like(signal)
    centers = np.arange(0, length + hop, hop)
    padded = np.pad(signal, (hop, grain))
    window = np.hanning(grain)
    order = rng.permutation(len(centers))
    # A cyclic reassignment removes every fixed point in the grain order.
    donors = np.empty_like(order)
    donors[order] = np.roll(order, 1)
    output = np.zeros_like(padded, dtype=float)
    weight = np.zeros_like(output)
    for position, donor in zip(centers, donors):
        source = centers[donor]
        output[position:position+grain] += padded[source:source+grain][::-1] * window
        weight[position:position+grain] += window
    selected = slice(hop, hop+length)
    audio = output[selected] / np.maximum(weight[selected], 1e-12)
    return audio * (np.linalg.norm(signal) / max(np.linalg.norm(audio), 1e-12))
