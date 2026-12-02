%% Evaluate Mandarin phonetic masking conditions
% Run run_mandarin_masking.m first.
clear; close all; clc;

matlabDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(matlabDir));
resultDir = fullfile(projectRoot, 'results', 'mandarin_phonetic_masking');
featurePath = fullfile(resultDir, 'prosody_features.mat');

if ~isfile(featurePath)
    error('Run archive/matlab/run_mandarin_masking.m before this script.');
end

load(featurePath, 'features', 'fs', 'inputPath');
[target, ~] = audioread(inputPath);
if size(target, 2) > 1
    target = mean(target, 2);
end
target = target(:);
target = target / (sqrt(mean(target .^ 2)) + eps);

maskerFiles = dir(fullfile(resultDir, '*_masker.wav'));
rows = cell(numel(maskerFiles), 7);

for index = 1:numel(maskerFiles)
    maskerPath = fullfile(maskerFiles(index).folder, maskerFiles(index).name);
    [masker, maskerFs] = audioread(maskerPath);
    if maskerFs ~= fs
        error('Sampling-rate mismatch in %s.', maskerFiles(index).name);
    end
    masker = masker(:);
    lengthUsed = min(numel(target), numel(masker));
    targetUsed = target(1:lengthUsed);
    maskerUsed = masker(1:lengthUsed);

    targetRms = sqrt(mean(targetUsed .^ 2));
    maskerRms = sqrt(mean(maskerUsed .^ 2));
    snrDb = 20 * log10((targetRms + eps) / (maskerRms + eps));

    overlap = spectralOverlap(targetUsed, maskerUsed);
    targetFeatures = estimate_mandarin_prosody(targetUsed, fs, 32, 10);
    maskerFeatures = estimate_mandarin_prosody(maskerUsed, fs, 32, 10);
    frameCount = min(numel(targetFeatures.f0), numel(maskerFeatures.f0));
    f0Correlation = normalizedCorrelation(targetFeatures.f0(1:frameCount), ...
        maskerFeatures.f0(1:frameCount));

    rows(index, :) = {maskerFiles(index).name, snrDb, overlap, ...
        f0Correlation, max(abs(maskerUsed)), ...
        mean(maskerFeatures.periodicity), lengthUsed / fs};
end

tableResult = cell2table(rows, 'VariableNames', ...
    {'masker', 'snrDb', 'spectralOverlap', 'f0Correlation', ...
     'peak', 'meanPeriodicity', 'durationSec'});
writetable(tableResult, fullfile(resultDir, 'masking_evaluation.csv'));
disp(tableResult);


function score = normalizedCorrelation(first, second)
first = first(:); second = second(:);
valid = isfinite(first) & isfinite(second);
first = first(valid); second = second(valid);
first = first - mean(first); second = second - mean(second);
score = sum(first .* second) / (sqrt(sum(first.^2) * sum(second.^2)) + eps);
end

function score = spectralOverlap(first, second)
fftLength = 2 ^ nextpow2(min(numel(first), 65536));
firstSpectrum = abs(fft(first, fftLength));
secondSpectrum = abs(fft(second, fftLength));
firstSpectrum = firstSpectrum(1:floor(fftLength / 2) + 1);
secondSpectrum = secondSpectrum(1:floor(fftLength / 2) + 1);
firstSpectrum = firstSpectrum / (sum(firstSpectrum) + eps);
secondSpectrum = secondSpectrum / (sum(secondSpectrum) + eps);
score = sum(min(firstSpectrum, secondSpectrum));
end
