%% Mandarin phonetic masking experiment
% This is the main MATLAB entry point for the Mandarin speech-masking model.
% It does not use white noise as the primary masker. It transforms the
% observed syllable envelope and F0 contour, then synthesizes harmonic,
% vowel-like and weak consonant-onset components.
clear; close all; clc;

matlabDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(matlabDir));
addpath(matlabDir);

outputDir = fullfile(projectRoot, 'results', 'mandarin_phonetic_masking');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

[target, fs, inputPath] = loadFirstMandarinWav(projectRoot);
target = target - mean(target);
target = target / (sqrt(mean(target .^ 2)) + eps);

frameMs = 32;
hopMs = 10;
features = estimate_mandarin_prosody(target, fs, frameMs, hopMs);
modes = {'tone_reversal', 'tone_crossing', 'syllable_stagger'};
snrList = [3, 0, -3];

for modeIndex = 1:numel(modes)
    mode = modes{modeIndex};
    [masker, parameters] = make_mandarin_phonetic_masker( ...
        target, fs, features, mode);

    audiowrite(fullfile(outputDir, [mode '_masker.wav']), masker, fs);
    for snrIndex = 1:numel(snrList)
        snrDb = snrList(snrIndex);
        mixed = mixAtSNR(target, masker, snrDb);
        outputName = sprintf('%s_mix_%+ddB.wav', mode, snrDb);
        audiowrite(fullfile(outputDir, outputName), mixed, fs);
    end
    parameters.inputPath = inputPath;
    parameters.snrList = snrList;
    save(fullfile(outputDir, [mode '_parameters.mat']), 'parameters');
end

save(fullfile(outputDir, 'prosody_features.mat'), 'features', 'fs', 'inputPath');
plotResults(target, fs, features, outputDir);
fprintf('Input: %s\n', inputPath);
fprintf('Results: %s\n', outputDir);
fprintf('Maskers: %s\n', strjoin(modes, ', '));


function [signal, fs, inputPath] = loadFirstMandarinWav(projectRoot)
candidate = fullfile(projectRoot, 'data', 'mixtures', 'mandarin_mix_A_B.wav');
if ~isfile(candidate)
    candidate = fullfile(projectRoot, 'data', 'mandarin_01.wav');
end
if isfile(candidate)
    [signal, fs] = audioread(candidate);
    inputPath = candidate;
else
    roots = {fullfile(projectRoot, 'data', 'mandarin'), ...
        fullfile(projectRoot, 'data', 'thchs30')};
    files = [];
    for rootIndex = 1:numel(roots)
        if isfolder(roots{rootIndex})
            files = [files; dir(fullfile(roots{rootIndex}, '**', '*.wav'))]; %#ok<AGROW>
        end
    end
    if isempty(files)
        fs = 16000;
        duration = 4;
        t = (0:1/fs:duration-1/fs)';
        syllableRate = 4.2;
        envelope = 0.25 + 0.75 * (0.5 + 0.5 * sin(2*pi*syllableRate*t));
        f0 = 185 + 35 * sin(2*pi*syllableRate*t + 0.7);
        phase = cumsum(2*pi*f0/fs);
        signal = envelope .* (sin(phase) + 0.4*sin(2*phase) + 0.2*sin(3*phase));
        inputPath = 'synthetic Mandarin-like test signal';
        return
    end
    inputPath = fullfile(files(1).folder, files(1).name);
    [signal, fs] = audioread(inputPath);
end
if size(signal, 2) > 1
    signal = mean(signal, 2);
end
signal = signal(:);
end


function mixed = mixAtSNR(target, masker, snrDb)
targetPower = sqrt(mean(target .^ 2));
maskerPower = sqrt(mean(masker .^ 2));
scale = targetPower / (10^(snrDb / 20) * (maskerPower + eps));
mixed = target + scale * masker;
peak = max(abs(mixed));
if peak > 0.99
    mixed = 0.99 * mixed / peak;
end
end


function plotResults(target, fs, features, outputDir)
figure('Color', 'w', 'Name', 'Mandarin phonetic masking');
subplot(3,1,1);
plot((0:numel(target)-1)/fs, target, 'k');
xlabel('Time (s)'); ylabel('Amplitude'); title('Target waveform');
grid on;

subplot(3,1,2);
plot(features.time, features.f0, 'Color', [0.80 0.20 0.10], 'LineWidth', 1.1);
xlabel('Time (s)'); ylabel('F0 (Hz)'); title('Estimated Mandarin-like pitch contour');
ylim([70 400]); grid on;

subplot(3,1,3);
plot(features.time, features.energy, 'Color', [0.10 0.35 0.75], 'LineWidth', 1.1);
xlabel('Time (s)'); ylabel('Normalized energy');
title('Syllable-rate amplitude envelope'); grid on;

saveas(gcf, fullfile(outputDir, 'prosody_features.png'));
end
