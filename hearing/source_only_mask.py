"""Source-only acoustic-phonetic masking for Mandarin speech."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, stft


def _smooth_control(length, sample_rate, hop, rng, interval_s, amount):
    if length <= 1 or amount == 0:
        return np.zeros(length, dtype=np.float64)
    duration = (length - 1) * hop / sample_rate
    count = max(4, int(np.ceil(duration / interval_s)) + 2)
    knot_t = np.linspace(0.0, duration, count)
    knot_v = rng.normal(size=count)
    frame_t = np.arange(length) * hop / sample_rate
    values = CubicSpline(knot_t, knot_v, bc_type="natural")(frame_t)
    values = gaussian_filter1d(values, sigma=max(1.0, interval_s * sample_rate / hop * 0.12))
    values /= max(float(np.std(values)), 1e-9)
    return amount * values


def _continuous_time_warp(wave, sample_rate, amount, rng):
    if amount == 0:
        return wave.copy()
    count = len(wave)
    knot_count = max(4, int(np.ceil((count - 1) / sample_rate / 0.55)) + 2)
    knot_t = np.linspace(0, count - 1, knot_count)
    knot_v = rng.normal(size=knot_count)
    noise = CubicSpline(knot_t, knot_v, bc_type="natural")(np.arange(count))
    noise = gaussian_filter1d(noise, sigma=max(1.0, 0.55 * sample_rate * 0.30))
    noise /= max(float(np.std(noise)), 1e-9)
    speed = np.clip(1.0 + amount * noise, 0.88, 1.12)
    source_pos = np.cumsum(speed)
    source_pos -= source_pos[0]
    source_pos *= (count - 1) / max(float(source_pos[-1]), 1e-9)
    return np.interp(source_pos, np.arange(count), wave)


def source_only_mask(
    wave, sample_rate=16000, *, strength=1.15, formant_warp=0.28,
    temporal_warp=0.0, seed=0,
):
    """Transform only this waveform; no donor clips, TTS, or inserted speech.

    Use temporal_warp=0 for tracks that must remain aligned in a dialogue mix.
    """
    x0 = np.asarray(wave, dtype=np.float64)
    if x0.ndim != 1 or len(x0) < 1024:
        raise ValueError("Expected a mono waveform with at least 1024 samples")
    if sample_rate < 8000:
        raise ValueError("sample_rate must be at least 8000 Hz")
    if not 0 <= strength <= 1.8:
        raise ValueError("strength must be between 0 and 1.8")
    if not 0 <= formant_warp <= 0.4:
        raise ValueError("formant_warp must be between 0 and 0.4")
    if not 0 <= temporal_warp <= 0.12:
        raise ValueError("temporal_warp must be between 0 and 0.12")
    if not np.isfinite(x0).all():
        raise ValueError("waveform contains non-finite samples")
    if strength == 0 and formant_warp == 0 and temporal_warp == 0:
        return x0.copy()

    rng = np.random.default_rng(seed)
    x = _continuous_time_warp(x0, sample_rate, temporal_warp, rng)
    n_fft, hop = 512, 128
    f, _, z = stft(
        x, fs=sample_rate, window="hann", nperseg=n_fft,
        noverlap=n_fft-hop, boundary="zeros", padded=True,
    )
    logmag = np.log(np.abs(z) + 1e-8)
    env = gaussian_filter1d(logmag, sigma=2.6, axis=0)
    frames = z.shape[1]
    d1 = _smooth_control(frames, sample_rate, hop, rng, 0.62, formant_warp)
    d2 = _smooth_control(frames, sample_rate, hop, rng, 0.86, formant_warp * 0.68)
    low = np.clip((f-220)/480, 0, 1) * np.clip((6100-f)/1100, 0, 1)
    upper = np.clip((f-1250)/2300, 0, 1) * np.clip((6100-f)/1100, 0, 1)
    warped_f = f[:, None] * (1 + low[:, None] * d1[None, :])
    warped_f *= 1 + upper[:, None] * d2[None, :]
    env_warp = np.empty_like(env)
    for frame in range(frames):
        env_warp[:, frame] = np.interp(
            warped_f[:, frame], f, env[:, frame],
            left=env[0, frame], right=env[-1, frame],
        )
    band = np.clip((f-180)/260, 0, 1) * np.clip((6100-f)/800, 0, 1)
    delta = np.clip(env_warp-env, -0.72, 0.72)
    gain = np.exp(strength * delta * band[:, None])
    tilt = _smooth_control(frames, sample_rate, hop, rng, 0.95, 0.55 * min(strength, 1.0))
    high = np.clip((f-2450)/1750, 0, 1) * np.clip((7100-f)/1000, 0, 1)
    gain *= np.exp(tilt[None, :] * high[:, None] * 0.07)

    _, y = istft(
        z * gain, fs=sample_rate, window="hann", nperseg=n_fft,
        noverlap=n_fft-hop, input_onesided=True, boundary=True,
    )
    y = y[:len(x0)]
    if len(y) < len(x0):
        y = np.pad(y, (0, len(x0)-len(y)))
    rms_in = np.sqrt(np.mean(x0*x0))
    rms_out = np.sqrt(np.mean(y*y))
    y *= rms_in / max(float(rms_out), 1e-12)
    if not np.isfinite(y).all():
        raise FloatingPointError("source_only_mask produced non-finite samples")
    return y


def process_target_track(
    mixture, target_track, retained_tracks, *, target_gain_db=-4.0,
    retained_gain_db=2.0, sample_rate=16000, strength=1.2,
    formant_warp=0.30, seed=0,
):
    """Mask one aligned estimate and retain the other tracks from the same mix."""
    if not -18.0 <= target_gain_db <= 0.0:
        raise ValueError("target_gain_db must be between -18 and 0 dB")
    if not 0.0 <= retained_gain_db <= 6.0:
        raise ValueError("retained_gain_db must be between 0 and 6 dB")
    mix = np.asarray(mixture, dtype=np.float64)
    target = np.asarray(target_track, dtype=np.float64)
    kept = [np.asarray(track, dtype=np.float64) for track in retained_tracks]
    if mix.ndim != 1 or target.shape != mix.shape:
        raise ValueError("mixture and target_track must be aligned mono arrays")
    if not kept or any(track.shape != mix.shape for track in kept):
        raise ValueError("retained_tracks must contain aligned mono arrays")
    if not all(np.isfinite(track).all() for track in [mix, target, *kept]):
        raise ValueError("audio tracks contain non-finite samples")

    retained_sum = np.sum(np.stack(kept, axis=0), axis=0)
    residual = mix - target - retained_sum
    masked = source_only_mask(
        target, sample_rate, strength=strength, formant_warp=formant_warp,
        temporal_warp=0.0, seed=seed,
    )
    target_gain = 10 ** (target_gain_db / 20)
    retained_gain = 10 ** (retained_gain_db / 20)
    output = residual + retained_gain * retained_sum + target_gain * masked
    peak = float(np.max(np.abs(output)))
    limiter_gain = min(1.0, 0.98 / max(peak, 1e-12))
    output *= limiter_gain

    def dbfs(signal):
        return float(20 * np.log10(max(np.sqrt(np.mean(signal*signal)), 1e-12)))

    report = {
        "target_gain_db": target_gain_db,
        "retained_gain_db": retained_gain_db,
        "target_input_rms_dbfs": dbfs(target),
        "target_masked_rms_dbfs": dbfs(masked),
        "target_output_rms_dbfs": dbfs(target_gain * masked),
        "retained_input_rms_dbfs": dbfs(retained_sum),
        "residual_rms_dbfs": dbfs(residual),
        "limiter_gain": limiter_gain,
        "time_warp_used": False,
        "donor_audio_used": False,
    }
    return output, report
