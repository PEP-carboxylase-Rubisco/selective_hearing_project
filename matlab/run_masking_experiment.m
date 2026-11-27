%% Backward-compatible entry point
% The project now uses Mandarin phonetic masking as the primary model.
clear; close all; clc;
run(fullfile(fileparts(mfilename('fullpath')), 'run_mandarin_masking.m'));
