"""Two-mic time-frequency masking with one stationary registration per person."""
import numpy as np
from scipy.signal import stft, istft


def spectrum(x):
    return stft(x,nperseg=512,noverlap=384)[2]


def split(mixture, registrations):
    z = spectrum(mixture)
    distances = []
    for recording in registrations.values():
        left,right = spectrum(recording)
        power = np.sum(abs(left)**2,axis=1)
        ratio = np.sum(right*left.conj(),axis=1)/(power+1e-10)
        residual = abs(z[1]-ratio[:,None]*z[0])**2
        distances.append(residual/(1+abs(ratio[:,None])**2))
    cost = np.array(distances)/(np.sum(abs(z)**2,axis=0)+1e-12)
    weights = np.exp(-18*(cost-cost.min(axis=0)))
    weights /= weights.sum(axis=0)
    return {key:istft(mask*z.mean(axis=0),nperseg=512,noverlap=384)[1][:mixture.shape[1]]
            for key,mask in zip(registrations,weights)}
