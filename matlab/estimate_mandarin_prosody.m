function features = estimate_mandarin_prosody(signal, fs, frameMs, hopMs)
%ESTIMATE_MANDARIN_PROSODY Estimate envelope, F0 and periodicity without
%requiring the Audio Toolbox.
%
% The estimates are deliberately low-dimensional. They describe the cues that
% are important for Mandarin masking: syllable-rate energy, voiced pitch and
% the strength of periodic voicing. They are not intended as an ASR front end.

signal = signal(:);
frameLength = max(16, round(frameMs * 1e-3 * fs));
hopLength = max(1, round(hopMs * 1e-3 * fs));
window = 0.5 - 0.5 * cos(2 * pi * (0:frameLength-1)' / (frameLength-1));

if numel(signal) < frameLength
    signal(end+1:frameLength) = 0;
end

frameCount = 1 + floor((numel(signal) - frameLength) / hopLength);
time = ((0:frameCount-1)' * hopLength + (frameLength - 1) / 2) / fs;
energy = zeros(frameCount, 1);
f0 = zeros(frameCount, 1);
periodicity = zeros(frameCount, 1);
centroid = zeros(frameCount, 1);
minLag = max(2, floor(fs / 500));
maxLag = min(frameLength - 2, ceil(fs / 80));
fftLength = 2 ^ nextpow2(frameLength);

for frameIndex = 1:frameCount
    first = (frameIndex - 1) * hopLength + 1;
    frame = signal(first:first + frameLength - 1) .* window;
    energy(frameIndex) = sqrt(mean(frame .^ 2) + eps);

    spectrum = abs(fft(frame, fftLength));
    positive = spectrum(1:floor(fftLength / 2) + 1);
    frequencies = (0:numel(positive)-1)' * fs / fftLength;
    centroid(frameIndex) = sum(frequencies .* positive) / (sum(positive) + eps);

    autocorrelation = real(ifft(abs(fft(frame, fftLength * 2)) .^ 2));
    autocorrelation = autocorrelation(1:frameLength);
    if autocorrelation(1) <= eps || maxLag <= minLag
        continue
    end

    candidate = autocorrelation(minLag:maxLag);
    [peak, relativeLag] = max(candidate);
    lag = minLag + relativeLag - 1;
    periodicity(frameIndex) = max(0, min(1, peak / (autocorrelation(1) + eps)));

    if periodicity(frameIndex) >= 0.30 && energy(frameIndex) >= 0.01 * max(energy)
        f0(frameIndex) = fs / lag;
    end
end

% A short temporal smoothing keeps the contour stable while retaining tone
% movement at the scale of a Mandarin syllable.
smoothLength = max(1, round(0.035 / (hopLength / fs)));
smoothKernel = ones(smoothLength, 1) / smoothLength;
energy = conv(energy, smoothKernel, 'same');
periodicity = conv(periodicity, smoothKernel, 'same');

valid = f0 > 0;
if nnz(valid) >= 2
    f0(~valid) = interp1(time(valid), f0(valid), time(~valid), 'linear', 'extrap');
elseif nnz(valid) == 1
    f0(:) = f0(valid);
else
    f0(:) = 180;
end
f0 = min(max(f0, 80), 500);

features = struct();
features.time = time;
features.energy = energy;
features.f0 = f0;
features.periodicity = periodicity;
features.spectralCentroid = centroid;
features.frameLength = frameLength;
features.hopLength = hopLength;
end
