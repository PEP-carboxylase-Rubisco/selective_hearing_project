function [masker, parameters] = make_mandarin_phonetic_masker(target, fs, features, mode)
%MAKE_MANDARIN_PHONETIC_MASKER Create a speech-like Mandarin masker.
%
% The masker is constructed from four cues rather than white noise:
%   1) a syllable-rate amplitude contour,
%   2) a transformed Mandarin-like F0 contour,
%   3) harmonic excitation with vowel-like resonances,
%   4) a weak aspiration/onset component gated by periodicity.
%
% mode can be 'tone_reversal', 'tone_crossing', or 'syllable_stagger'.

target = target(:);
sampleCount = numel(target);
sampleTime = (0:sampleCount-1)' / fs;
frameTime = features.time(:);

frameEnergy = features.energy(:);
frameEnergy = frameEnergy / (max(frameEnergy) + eps);
frameEnergy = max(frameEnergy, 0.04);
envelope = interp1(frameTime, frameEnergy, sampleTime, 'linear', 'extrap');
envelope = min(max(envelope, 0.04), 1.0);

frameF0 = features.f0(:);
medianF0 = median(frameF0(frameF0 > 0));
if isempty(medianF0) || ~isfinite(medianF0)
    medianF0 = 180;
end
f0Contour = max(frameF0, 80);
relativeTone = log2(f0Contour / medianF0);

switch lower(mode)
    case 'tone_reversal'
        transformedTone = -1.25 * relativeTone;
        shiftedEnvelope = envelope;
        pitchOffset = 0;
    case 'tone_crossing'
        transformedTone = 1.10 * circshift(relativeTone, 2);
        shiftedEnvelope = circshift(envelope, round(0.045 * fs));
        pitchOffset = 2.5;
    case 'syllable_stagger'
        transformedTone = 0.80 * relativeTone;
        shiftedEnvelope = circshift(envelope, round(0.115 * fs));
        pitchOffset = -2.0;
    otherwise
        error('Unknown masker mode: %s', mode);
end

maskerF0Frames = medianF0 * 2 .^ transformedTone;
maskerF0Frames = maskerF0Frames * 2 ^ (pitchOffset / 12);
maskerF0Frames = min(max(maskerF0Frames, 100), 360);
maskerF0 = interp1(frameTime, maskerF0Frames, sampleTime, 'linear', 'extrap');

% Continuous phase avoids clicks at frame boundaries.
phase = cumsum(2 * pi * maskerF0 / fs);
harmonic = sin(phase) ...
    + 0.48 * sin(2 * phase + 0.2) ...
    + 0.24 * sin(3 * phase + 0.5) ...
    + 0.12 * sin(4 * phase + 0.8);

% Two fixed resonators approximate an open Mandarin vowel space. The
% bandwidth is intentionally broad so the output stays masker-like.
formant1 = resonator(harmonic, fs, 520, 90);
formant2 = resonator(harmonic, fs, 1450, 150);
vowelLike = 0.72 * formant1 + 0.28 * formant2;

periodicity = interp1(frameTime, features.periodicity(:), sampleTime, 'linear', 'extrap');
periodicity = min(max(periodicity, 0), 1);

% The onset component is gated by low periodicity and follows the syllable
% envelope. It represents consonant/aspiration energy instead of broadband
% noise masking the complete signal.
rng(17);
excitation = randn(sampleCount, 1);
aspiration = filter([1 -0.94], 1, excitation);
aspiration = aspiration / (max(abs(aspiration)) + eps);
onsetGate = min(max(1 - periodicity, 0), 1);
onsetGate = onsetGate .* min(max([0; diff(shiftedEnvelope)] * 16 + 0.15, 0), 1);

masker = shiftedEnvelope .* (0.80 * vowelLike + 0.16 * onsetGate .* aspiration);
masker = masker - mean(masker);
masker = masker / (sqrt(mean(masker .^ 2)) + eps);

parameters = struct();
parameters.mode = mode;
parameters.medianF0 = medianF0;
parameters.pitchOffsetSemitones = pitchOffset;
parameters.frameMs = 32;
parameters.hopMs = 10;
parameters.description = 'Syllable envelope + transformed F0 + harmonic/formant excitation';
end


function output = resonator(input, fs, centerFrequency, bandwidth)
% A stable second-order resonator using only base MATLAB filter().
radius = exp(-pi * bandwidth / fs);
angle = 2 * pi * centerFrequency / fs;
b = (1 - radius) * [1 0 -1];
a = [1 -2 * radius * cos(angle) radius ^ 2];
output = filter(b, a, input);
output = output / (sqrt(mean(output .^ 2)) + eps);
end
