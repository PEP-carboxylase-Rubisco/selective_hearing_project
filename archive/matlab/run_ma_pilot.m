% Four recorded tones, fixed versus inverted F0 with identical synthesis.
here = fileparts(mfilename('fullpath'));
addpath(here);
root = fileparts(fileparts(here));
out = fullfile(root,'results','ma_pilot');
if ~isfolder(out), mkdir(out); end
for tone = 1:4
    id = sprintf('cmn-ma%d',tone);
    [x,fs] = audioread(fullfile(root,'data','tone_pilot',[id '.mp3']));
    x = mean(x,2);
    x = x - mean(x);
    f = estimate_mandarin_prosody(x,fs,32,10);
    flat = f;
    flat.f0(:) = median(f.f0);
    a = make_mandarin_phonetic_masker(x,fs,flat,'tone_reversal');
    b = make_mandarin_phonetic_masker(x,fs,f,'tone_reversal');
    stimuli = [x, x+a*norm(x)/norm(a), x+b*norm(x)/norm(b)];
    stimuli = 0.95 * stimuli / max(abs(stimuli(:)));
    names = {'clean','flat','inverse'};
    for k = 1:3
        audiowrite(fullfile(out,[id '_' names{k} '.wav']),stimuli(:,k),fs);
    end
end
fprintf('12 stimuli saved in %s\n',out);
