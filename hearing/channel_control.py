"""Shared offline channel controls for spatial and enrolled neural extraction."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from .phonetic_competitor import RATE, synthesize

CONCEAL = .96
BOOST = .50


def confusion_track(target, others):
    """Soft speech-like replacement, enabled where the selected track dominates."""
    window = RATE//20
    target_power = uniform_filter1d(target**2, window)
    others_power = sum(uniform_filter1d(track**2, window) for track in others)
    dominance = np.clip((target_power/(target_power+others_power+1e-12)-.60)/.30,0,1)
    activity = np.sqrt(np.maximum(target_power,0))
    gate = uniform_filter1d(dominance*activity,window)
    units = [("m","a",2),("m","eng",3),("b","ang",4),("m","an",1)]
    pattern = np.concatenate([synthesize(*unit, duration=.22, tone_depth=.22, onset_level=.25)
                              for unit in units])
    pattern /= np.sqrt(np.mean(pattern**2))
    bed = np.resize(pattern,len(target))*gate
    # The added speech-like layer stays 22 dB below the selected input track.
    limit = 10**(-22/20)*np.linalg.norm(target)
    return bed * min(.08,limit/max(np.linalg.norm(bed),1e-12))


def remix(channels, *, confuse=None, enhance=None, add_masker=True):
    if not channels or any(key is not None and key not in channels for key in (confuse,enhance)):
        raise ValueError("Select speakers that exist in the channel registry")
    if confuse is not None and confuse == enhance:
        raise ValueError("Choose different speakers or leave one control off")
    base = sum(channels.values())
    output = base.copy()
    if confuse is not None:
        track = channels[confuse]
        output -= CONCEAL*track
        if add_masker:
            others = [x for name,x in channels.items() if name!=confuse]
            output += confusion_track(track,others)
    if enhance is not None:
        output += BOOST*channels[enhance]
    return output
