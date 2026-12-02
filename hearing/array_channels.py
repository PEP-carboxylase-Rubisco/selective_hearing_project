"""Enrollment-conditioned array separation with spatial covariance templates."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import stft, istft


def separate(mixture, registrations, *, frame_prior=False, prior_weight=1.5,
             spatial_demix=False):
    """Return soft-partitioned mic-0 tracks, using all available microphones."""
    if mixture.ndim != 2 or mixture.shape[0]<2 or not registrations:
        raise ValueError("Expected a multichannel recording and enrollment recordings")
    def transform(wave):
        return stft(wave,nperseg=512,noverlap=384)[2]

    z = transform(mixture)
    power = np.sum(abs(z)**2,axis=0)
    scores = []
    examples = []
    steering_vectors = []
    for recording in registrations.values():
        if recording.shape[0] != mixture.shape[0]:
            raise ValueError("Mix and enrollment channels must match")
        registered = transform(recording)
        if frame_prior:
            feats, energy = spatial_features(registered)
            examples.append(feats[energy >= np.percentile(energy, 25)])
        spec = registered.transpose(1,0,2)
        covariance = spec @ spec.conj().transpose(0,2,1)
        _, vectors = np.linalg.eigh(covariance)
        steering = vectors[:,:,-1]
        steering_vectors.append(steering)
        coherence = abs(np.einsum("fm,mft->ft",steering.conj(),z))**2
        scores.append(gaussian_filter(coherence/(power+1e-12),(1,1.5)))
    score = np.asarray(scores)
    logits = 32*score
    if frame_prior:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        labels = np.repeat(np.arange(len(examples)), [len(x) for x in examples])
        classifier = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced",max_iter=300))
        classifier.fit(np.concatenate(examples), labels)
        features, _ = spatial_features(z)
        posterior = classifier.predict_proba(features).T
        # A probability floor keeps alternatives available in overlapping speech.
        logits += prior_weight*np.log(.08 + posterior[:,None,:])
    weights = np.exp(logits-np.max(logits,axis=0))
    weights /= weights.sum(axis=0)
    if spatial_demix:
        # Regularized inversion limits noise amplification when directions coincide.
        steering = np.stack(steering_vectors, axis=-1)
        adjoint = steering.conj().swapaxes(1, 2)
        gram = adjoint @ steering
        inverse = np.linalg.solve(gram + .08*np.eye(len(registrations)), adjoint)
        components = (inverse @ z.transpose(1, 0, 2))*steering[:, 0, :, None]
        components = components.transpose(1, 0, 2)
        residual = z[0]-components.sum(axis=0)
        spectra = components + weights*residual
    else:
        spectra = weights*z[0]
    return {person:istft(spec,nperseg=512,noverlap=384)[1][:mixture.shape[-1]]
            for person,spec in zip(registrations,spectra)}

def spatial_features(spectrum):
    """Band-wise channel ratios and cross-channel phase over short frames."""
    features = []
    total = np.sum(abs(spectrum)**2,axis=(0,1))
    for band in np.array_split(spectrum[:,3:193],12,axis=1):
        power = np.sum(abs(band)**2,axis=1)
        energy = np.maximum(np.sum(power,axis=0),1e-12)
        features.extend(np.log((power+1e-12)/(energy+1e-12)))
        adjacent = np.roll(band,1,axis=0)
        crossed = np.sum(band*adjacent.conj(),axis=1)
        coherence = crossed/np.sqrt(power*np.roll(power,1,axis=0)+1e-14)
        features.extend(coherence.real)
        features.extend(coherence.imag)
    return gaussian_filter(np.stack(features).T,(2,0)), total
