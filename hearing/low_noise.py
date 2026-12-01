"""A speech-derived masker constrained to target-dominant time-frequency bins."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import stft, istft
from .masking import harmonic_masker


def protected_masker(target, kept=(), budget=.06):
    """Return a mono 16 kHz masker, capped relative to the target RMS."""
    def spectrum(signal):
        return stft(signal,nperseg=512,noverlap=384)[2]

    target_power = abs(spectrum(target))**2
    kept_power = sum(abs(spectrum(signal))**2 for signal in kept)
    share = target_power/(target_power+kept_power+1e-12)
    activity = target_power/(target_power+.02*target_power.max()+1e-12)
    gate = gaussian_filter(np.clip((share-.75)/.20,0,1)*activity,(1,2))
    harmonic = harmonic_masker(target)
    bandlimited = spectrum(harmonic)*gate
    shaped = istft(bandlimited,nperseg=512,noverlap=384)[1][:len(target)]
    # Scale down only. Compensating for the gate would amplify brief bursts.
    limit = budget*np.linalg.norm(target)
    return shaped*min(budget,limit/max(np.linalg.norm(shaped),1e-12))
