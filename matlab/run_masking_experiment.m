%% Mandarin speech masking model
clear; close all; clc;
projectRoot = fileparts(fileparts(mfilename('fullpath')));
inputPath = fullfile(projectRoot,'data','mandarin_01.wav');
outputDir = fullfile(projectRoot,'results','matlab_masking');
if ~exist(outputDir,'dir'), mkdir(outputDir); end
if ~isfile(inputPath)
    fs = 16000; t = (0:1/fs:3-1/fs)';
    env = 0.5 + 0.5*sin(2*pi*1.2*t);
    target = env.*(0.55*sin(2*pi*220*t)+0.25*sin(2*pi*440*t));
else
    [target,fs] = audioread(inputPath);
    if size(target,2)>1, target=mean(target,2); end
    target=target(:);
end
target=target-mean(target); target=target/max(rms(target),eps);
snrList=[6 3 0 -3]; names={'white','speech_shaped','prosody_competitive'};
for m=1:numel(names)
    masker=makeMasker(names{m},target,fs);
    for k=1:numel(snrList)
        mixed=mixAtSNR(target,masker,snrList(k));
        audiowrite(fullfile(outputDir,sprintf('%s_%+ddB.wav',names{m},snrList(k))),mixed,fs);
    end
end
[mixed,fs2]=audioread(fullfile(outputDir,'prosody_competitive_0dB.wav'));
figure('Color','w'); subplot(2,1,1); spectrogram(target,hann(512),384,1024,fs,'yaxis'); title('Target'); ylim([0 8]);
subplot(2,1,2); spectrogram(mixed,hann(512),384,1024,fs2,'yaxis'); title('Prosody competitive 0 dB'); ylim([0 8]);
saveas(gcf,fullfile(outputDir,'spectrogram_comparison.png')); save(fullfile(outputDir,'experiment_parameters.mat'),'fs','snrList','names');

function masker=makeMasker(kind,target,fs)
    rng(42); masker=randn(size(target));
    if strcmp(kind,'speech_shaped')
        [B,A]=butter(6,[100 7000]/(fs/2),'bandpass'); masker=filtfilt(B,A,masker);
    elseif strcmp(kind,'prosody_competitive')
        t=(0:numel(target)-1)'/fs; env=0.55+0.45*sin(2*pi*4.5*t); f0=180+45*sin(2*pi*4.5*t);
        masker=masker.*env.*sin(2*pi*f0.*t); [B,A]=butter(4,[120 5000]/(fs/2),'bandpass'); masker=filtfilt(B,A,masker);
    end
    masker=masker-mean(masker); masker=masker/max(rms(masker),eps);
end

function mixed=mixAtSNR(target,masker,snrDb)
    masker=masker*rms(target)/(10^(snrDb/20)*max(rms(masker),eps)); mixed=target+masker;
    peak=max(abs(mixed)); if peak>0.99, mixed=mixed/peak*0.99; end
end
