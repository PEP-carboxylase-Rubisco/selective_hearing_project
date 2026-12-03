# Source-only Mandarin masking — prototype v0.1

The earlier `mandarin_audio_demo` outputs do not satisfy the source-only requirement: the single-speaker output used A11_0/A11_1 as donor material for A11_2, and the multi-speaker output used enrollment speech excerpts as replacement carriers. Keep those as historical experiments, not as the final source-only algorithm.

## Processing principle

`hearing/source_only_mask.py` transforms only the supplied waveform:
1. Optional small continuous time deformation for isolated single-speaker audio (no cuts or joins).
2. STFT and smooth spectral-envelope estimation.
3. Slowly varying formant-region envelope warping, retaining the input's complex STFT phase and fine harmonic structure.
4. Inverse STFT and whole-clip RMS matching.

This is an experimental acoustic-phonetic transformation, not a trained Mandarin phoneme recognizer. It may reduce some vowel/consonant cues, but has not yet been shown to make every sentence unintelligible. Human blind listening and fixed ASR comparison remain necessary.

## Single-speaker command

```bash
python scripts/source_only_mask.py input.wav results/source_only/02_single_source_only.wav --strength 1.15 --formant-warp 0.28 --temporal-warp 0.015 --seed 13
```

Requires NumPy and SciPy. Keeps sample rate, sample count and whole-clip RMS. A local output was generated from the uploaded 7.63-second, 16 kHz mono test input and checked; the WAV is not committed here.

## Multi-speaker target-track processing

Use `process_target_track()` after obtaining aligned speaker estimates from the same current mixture. Target and retained tracks must share sample count and time origin, and must be estimates from the current mixture—not recordings from other sessions. Multi-speaker processing sets time warp to zero. Residual mixture energy is preserved; no replacement carrier is added.

A single mono mixture is not enough to reliably select one of three overlapping speakers. Use a multichannel recording or validated separated tracks. The uploaded three-person original in this conversation is mono, so it cannot support a new A/B/C speaker-specific separation experiment.

## Checks

```bash
python -m unittest discover -s tests
```

Tests cover identity at zero strength, sample-count and RMS preservation, finite output, and aligned target-track recombination.

## Limitations

The new single-speaker waveform is a genuine transformation of the supplied original, not a splice or generated imitation. This prototype has not undergone a blind naturalness/intelligibility study. ASR error increase alone is not proof of privacy. Compare original, source-only masking, gain-only attenuation, and conventional filtering at matched loudness. The new three-person experiment must use one continuous recording and document channel mapping, overlap, level balance, and manual accent review.
