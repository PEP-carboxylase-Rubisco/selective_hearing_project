"""Protect retained speech when applying optional masking to a selected speaker."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .masking import harmonic_masker


def focus(kept, unwanted, masking=False):
    """16 kHz mono. Return focused mix and the optional added masker."""
    # Sum powers so simultaneous retained voices cannot cancel the activity gate.
    protected = sum(uniform_filter1d(x*x,481) for x in kept)
    unwanted_power = uniform_filter1d(unwanted*unwanted,481)
    dominant = unwanted_power/(protected+unwanted_power+1e-10)
    gate = np.clip((dominant-.72)/.23,0,1)
    gate *= np.clip(unwanted_power/(.05*unwanted_power.max()+1e-10),0,1)
    gate = uniform_filter1d(gate,321)
    # Suppress remaining B more strongly when its estimated channel dominates.
    residual = (.10-.07*gate)*unwanted
    added = np.zeros_like(unwanted)
    if masking:
        added = .025 * gate * harmonic_masker(unwanted)
        budget = min(.025*np.linalg.norm(unwanted),.4*np.linalg.norm(residual))
        added *= min(1,budget/max(np.linalg.norm(added),1e-12))
    return sum(kept)+residual+added,added
