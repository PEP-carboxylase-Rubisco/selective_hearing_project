"""Enrollment-conditioned array separation with spatial covariance templates."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import stft, istft


def separate(mixture, registrations):
    """Return soft-partitioned mic-0 tracks, using all available microphones."""
    if mixture.ndim != 2 or mixture.shape[0]<2 or not registrations:
        raise ValueError("Expected a multichannel recording and enrollment recordings")
    def transform(wave):
        return stft(wave,nperseg=512,noverlap=384)[2]

    z = transform(mixture)
    power = np.sum(abs(z)**2,axis=0)
    scores = []
    for recording in registrations.values():
        if recording.shape[0] != mixture.shape[0]:
            raise ValueError("Mix and enrollment channels must match")
        spec = transform(recording).transpose(1,0,2)
        covariance = spec @ spec.conj().transpose(0,2,1)
        _, vectors = np.linalg.eigh(covariance)
        steering = vectors[:,:,-1]
        coherence = abs(np.einsum("fm,mft->ft",steering.conj(),z))**2
        scores.append(gaussian_filter(coherence/(power+1e-12),(1,1.5)))
    score = np.asarray(scores)
    weights = np.exp(32*(score-np.max(score,axis=0)))
    weights /= weights.sum(axis=0)
    return {person:istft(mask*z[0],nperseg=512,noverlap=384)[1][:mixture.shape[-1]]
            for person,mask in zip(registrations,weights)}
