"""Replace labeled Mandarin syllables using speech from the same speaker."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from .native_mandarin import RATE


@dataclass(frozen=True)
class Syllable:
    start: int
    stop: int
    char: str
    initial: str
    final: str
    pitch: tuple[float, float, float]


def energy(wave, seconds):
    """Smoothed amplitude envelope, with safe handling of floating point drift."""
    return np.sqrt(np.maximum(uniform_filter1d(wave**2, round(seconds*RATE)), 0))


def syllables(wave, tokens, timestamps):
    """Map ASR characters to approximate syllables and measure their voicing."""
    import parselmouth
    from pypinyin import Style, lazy_pinyin

    if len(wave) < .1*RATE:
        return []
    power = energy(wave, .012)
    marks = []
    for token, time in zip(tokens, timestamps):
        sample = round(time*RATE)
        lo, hi = max(0, sample-192), min(len(wave), sample+193)
        if lo < hi:
            cost = power[lo:hi] + .15*power[min(max(sample, 0), len(wave)-1)]*abs(np.arange(lo, hi)-sample)/192
            marks.append((lo+int(np.argmin(cost)), token))
    text = "".join(label if len(label) == 1 and "\u4e00" <= label <= "\u9fff" else " "
                   for _, label in marks)
    initials = lazy_pinyin(text, style=Style.INITIALS, strict=True, errors=lambda s: list(s))
    finals = lazy_pinyin(text, style=Style.FINALS, strict=True, errors=lambda s: list(s))
    pitch = parselmouth.Sound(wave, RATE).to_pitch(time_step=.010, pitch_floor=70, pitch_ceiling=520)
    f0, times = pitch.selected_array["frequency"], pitch.xs()*RATE
    units = []
    next_marks = [start for start, _ in marks[1:]] + [len(wave)]
    for i, ((start, _), next_start) in enumerate(zip(marks, next_marks)):
        if text[i] == " " or next_start-start < .065*RATE or not finals[i]:
            continue
        stop = min(next_start, start+round(.50*RATE))
        local = power[start:stop]
        active = np.flatnonzero(local >= max(.001, np.max(local)*.13))
        if not len(active):
            continue
        stop = min(stop, start+int(active[-1])+round(.012*RATE))
        if stop-start < .065*RATE:
            continue
        voiced = f0[(times >= start) & (times < stop) & (f0 > 0)]
        contour = (tuple(map(float, (np.median(voiced[:3]), np.median(voiced), np.median(voiced[-3:]))))
                   if voiced.size else (0., 0., 0.))
        units.append(Syllable(start, stop, text[i], initials[i], finals[i], contour))
    return units


def pitch_gap(a, b):
    return abs(np.log2(a/b)) if a and b else .18


def choose_units(slots, recordings, seed, *, gentle=False):
    """Pick legal donor syllables using duration and pitch-continuity costs."""
    relatives = {(a.char, b.char) for _, units in recordings for a, b in zip(units, units[1:])}
    bank = [(wave, item) for wave, units in recordings for item in units
            if .10*RATE <= item.stop-item.start <= .42*RATE]
    if not bank:
        raise ValueError("No eligible Mandarin donors")
    brightness = {}
    if gentle:
        for wave, donor in bank:
            phrase = wave[donor.start:donor.stop]
            sharp = band(phrase, 2900, "highpass")
            brightness[id(donor)] = np.linalg.norm(sharp)/max(np.linalg.norm(phrase), 1e-9)
    rng = np.random.default_rng(seed)
    previous = None
    recent = deque(maxlen=4)
    usage = Counter()
    for slot in slots:
        duration = slot.stop-slot.start
        legal = [(wave, donor) for wave, donor in bank
                 if donor.initial != slot.initial and donor.final != slot.final
                 and (previous is None or (donor.char != previous.char
                      and (previous.char, donor.char) not in relatives))]
        if not legal:
            # Never reinsert an unchanged syllable when the bank has no match.
            previous = None
            continue
        def cost(pair):
            donor = pair[1]
            ratio = duration/(donor.stop-donor.start)
            return ((4.1 if gentle else 2.5)*abs(np.log(ratio)) + 1.25*pitch_gap(slot.pitch[1], donor.pitch[1])
                    + ((2.3 if gentle else 1.05)*pitch_gap(previous.pitch[2], donor.pitch[0])
                       if previous else 0)
                    + 2.6*brightness.get(id(donor), 0)
                    + .65*(donor.char in recent) + .08*usage[donor.char]
                    + rng.uniform(0, .52))
        wave, donor = min(legal, key=cost)
        yield slot, wave, donor
        previous = donor
        recent.append(donor.char)
        usage[donor.char] += 1


def resize(wave, size):
    """Use Praat TD-PSOLA with a limited duration change."""
    import parselmouth
    from parselmouth.praat import call

    ratio = float(np.clip(size/len(wave), .75, 1.30))
    if abs(ratio-1) > .04:
        try:
            wave = call(parselmouth.Sound(wave, RATE), "Lengthen (overlap-add)",
                        70, 520, ratio).values[0]
        except parselmouth.PraatError:
            pass
    return wave[:size]


def resynthesize(target, slots, recordings, seed, *, smooth=False, gentle=False):
    """Place forward donor syllables in the original timing, with smooth joins."""
    carrier = np.zeros_like(target)
    boundaries = round((.028 if gentle else .017 if smooth else .006)*RATE)
    target_level = energy(target, .070)
    selected = []
    chosen = list(choose_units(slots, recordings, seed, gentle=gentle))
    last_level = None
    for index, (slot, wave, donor) in enumerate(chosen):
        end = slot.stop
        if smooth and index+1 < len(chosen):
            following = chosen[index+1][0]
            if 0 <= following.start-slot.stop < .070*RATE:
                end = following.start
        size = min(end-slot.start+boundaries, len(target)-slot.start)
        recorded = wave[donor.start:donor.stop]
        # Keep short stretches in the original recording when they fit naturally.
        natural_margin = .052 if gentle else .032
        unit = (recorded[:size] if smooth and abs(len(recorded)-size) < natural_margin*RATE
                else resize(recorded, size)).copy()
        if len(unit) < 2*boundaries:
            continue
        level = np.median(target_level[slot.start:slot.stop])
        if smooth and last_level is not None and slot.start-chosen[index-1][0].stop < .075*RATE:
            memory = .52 if gentle else .32
            level = (1-memory)*level+memory*last_level
        last_level = level
        scale = float(np.clip(level /
                              max(np.sqrt(np.mean(unit**2)), .001), .08, 4.))
        fade = np.sin(np.linspace(0, np.pi/2, boundaries))**2
        unit[:boundaries] *= fade
        unit[-boundaries:] *= fade[::-1]
        carrier[slot.start:slot.start+len(unit)] += scale*unit
        selected.append(dict(sample=slot.start, original=slot.char, replacement=donor.char,
            original_initial=slot.initial, replacement_initial=donor.initial,
            original_final=slot.final, replacement_final=donor.final))
    return carrier, selected


def match_opening(opening, previous, transition):
    """Temper front-half harshness using the untouched tail as a reference."""
    blend_end = round(transition[1]*RATE)
    blend_start = round(transition[0]*RATE)
    clean = soften(opening)
    high = band(clean, 2900, "highpass")
    tail = previous[blend_end:]
    tail_high = band(tail, 2900, "highpass")
    ref = np.percentile(energy(tail_high, .020), 88)
    high_level = energy(high, .020)
    excess = np.clip(1-ref/np.maximum(high_level, 1e-9), 0, .82)
    clean -= gaussian_filter1d(excess, .009*RATE)*high
    # Blend only inside a short pause, then retain the original tail sample for sample.
    alpha = np.sin(np.linspace(0, np.pi/2, blend_end-blend_start))**2
    result = previous.copy()
    result[:blend_start] = clean[:blend_start]
    sl = slice(blend_start, blend_end)
    result[sl] = (1-alpha)*clean[sl]+alpha*previous[sl]
    return result


def resynthesize_phrases(target, slots, recordings, phrase_ranges):
    """Replace short speech runs with contiguous pieces of the same speaker."""
    carrier = np.zeros_like(target)
    target_level = energy(target, .050)
    bank = {n: [] for n in (1, 2, 3)}
    for wave, units in recordings:
        for i in range(len(units)):
            for n in bank:
                block = units[i:i+n]
                if len(block) != n or any(b.start-a.stop > .045*RATE
                                           for a, b in zip(block, block[1:])):
                    continue
                sound = wave[block[0].start:block[-1].stop]
                if not .085*n <= len(sound)/RATE <= .42*n:
                    continue
                brightness = np.linalg.norm(band(sound, 2900, "highpass"))
                arc = energy(sound, .012)
                quiet = arc < .14*np.percentile(arc, 85)
                edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
                longest_gap = max(edges[1::2]-edges[::2], default=0)/RATE
                if longest_gap <= .085:
                    bank[n].append((block, sound, brightness/max(np.linalg.norm(sound), 1e-9),
                                    longest_gap))

    edited = []
    for a, b in phrase_ranges:
        region = [slot for slot in slots if a*RATE <= slot.start < b*RATE]
        if not region:
            continue
        end_of_phrase = min(round(b*RATE), region[-1].stop+round(.020*RATE))
        spent = {0: (0., [])}
        for first in range(len(region)):
            if first not in spent:
                continue
            score, path = spent[first]
            for n, options in bank.items():
                last = first+n
                if last > len(region):
                    continue
                group = region[first:last]
                destination = region[last].start if last < len(region) else end_of_phrase
                budget = destination-group[0].start
                for block, sound, brightness, gap in options:
                    if any(src.initial == dst.initial or src.final == dst.final
                           for src, dst in zip(group, block)):
                        continue
                    # Keep edits to the end of the block, retaining native internal transitions.
                    change = np.log(len(sound)/budget)
                    if not -.27 <= change <= .33:
                        continue
                    reuse = sum(u.char == v.char for u in block for _, old, *_ in path for v in old)
                    join = pitch_gap(path[-1][1][-1].pitch[2], block[0].pitch[0]) if path else 0
                    cost = (score+.68+4.4*abs(change)+1.6*brightness+10*gap+.10*reuse+.7*join
                            +.37*pitch_gap(group[0].pitch[1], block[0].pitch[1]))
                    if last not in spent or cost < spent[last][0]:
                        spent[last] = (cost, path+[(group, block, sound, destination)])
        if len(region) not in spent:
            raise ValueError("No natural donor sequence covers the complete opening phrase")
        for group, block, sound, destination in spent[len(region)][1]:
            start = group[0].start
            # Natural voiced overlap is limited to adjacent units. Phrase pauses remain intact.
            margin = round(.014*RATE)
            length = min(destination-start+margin, len(target)-start)
            if len(sound) < length:
                sound = resize(sound, length)
            else:
                sound = sound[:length]
            sound = sound.copy()
            level = np.percentile(target_level[start:destination], 62)
            gain = np.clip(level/max(np.sqrt(np.mean(sound**2)), .001), .38, 2.1)
            edge = min(margin, len(sound)//3)
            fade = np.sin(np.linspace(0, np.pi/2, edge))**2
            sound[:edge] *= fade
            sound[-edge:] *= fade[::-1]
            carrier[start:start+len(sound)] += gain*sound
            edited.extend(dict(sample=s.start, original=s.char, replacement=d.char,
                               original_initial=s.initial, replacement_initial=d.initial,
                               original_final=s.final, replacement_final=d.final,
                               donor_block_size=len(block))
                          for s, d in zip(group, block))
    return carrier, edited


def continuous_bank(recordings, lengths=(.55, 3.6)):
    """Collect forward speech excerpts with natural transitions inside each excerpt."""
    choices = []
    for wave, units in recordings:
        for first, unit in enumerate(units):
            for last in range(first+2, min(first+19, len(units))):
                end = units[last]
                duration = (end.stop-unit.start)/RATE
                if duration > lengths[1]:
                    break
                if duration < lengths[0]:
                    continue
                sound = wave[unit.start:end.stop]
                rms = np.sqrt(np.mean(sound**2))
                if rms < 1e-5:
                    continue
                high = np.sqrt(np.mean(band(sound, 2750, "highpass")**2))/rms
                envelope = energy(sound, .020)
                pauses = np.mean(envelope < .15*np.percentile(envelope, 85))
                label = "".join(item.char for item in units[first:last+1])
                choices.append((sound, high, pauses, label))
    if not choices:
        raise ValueError("No continuous speech excerpts in enrollment")
    return choices


def continuous_replacement(target, intervals, bank, *, avoid=""):
    """Use one quiet, continuous recording per speech run with gradual edges."""
    wave = np.zeros_like(target)
    chosen = []
    used = set()
    bigrams = set(zip(avoid, avoid[1:]))
    for a, b in intervals:
        n = b-a
        if n < round(.18*RATE):
            continue
        def cost(item):
            source, sibilance, pauses, label = item
            shared_pairs = sum(pair in bigrams for pair in zip(label, label[1:]))
            ratio = len(source)/n
            return (5.0*abs(np.log(ratio)) + 5.0*sibilance + 2.0*pauses
                    + 3.0*shared_pairs + 1.2*(label in used))

        donor, _, _, label = min(bank, key=cost)
        # Retain the original recorded pitch and timing, without pitch resynthesis.
        sound = donor[:n].copy()
        if len(sound) < round(.10*RATE):
            continue
        end = len(sound)
        fade_n = min(round(.035*RATE), end//4)
        fade = np.sin(np.linspace(0, np.pi/2, fade_n))**2
        sound[:fade_n] *= fade
        sound[-fade_n:] *= fade[::-1]
        gain = np.linalg.norm(target[a:b])/max(np.linalg.norm(sound), 1e-8)
        wave[a:a+end] += sound*min(gain, 5.)
        chosen.append({"start": a/RATE, "end": (a+end)/RATE, "donor_asr": label})
        used.add(label)
    return wave, chosen


def estimated_runs(track, others):
    """Derive candidate talkspurts without using timestamp or transcript annotations."""
    level = energy(track, .052)
    rival = np.sqrt(sum(energy(x, .052)**2 for x in others))
    active = (level > .085*np.percentile(level, 90)) & (level > .65*rival)
    active = maximum_filter1d(active, round(.10*RATE))
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    intervals = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b-a < .24*RATE:
            continue
        count = int(np.ceil((b-a)/(3.45*RATE)))
        parts = np.linspace(a, b, count+1, dtype=int)
        for start, stop in zip(parts, parts[1:]):
            intervals.append((int(start), int(stop)))
    return intervals


def band(wave, cutoff, kind):
    return sosfiltfilt(butter(2, cutoff, btype=kind, fs=RATE, output="sos"), wave)


def soften(carrier):
    """Cancel low-frequency air bursts and soften sharp high-frequency peaks."""
    bass = band(carrier, 155, "lowpass")
    high = band(carrier, 3450, "highpass")
    body = band(carrier, (230, 3000), "bandpass")
    mid = energy(body, .024)
    floor = max(np.percentile(mid, 80)*.08, 1e-8)
    bass_ratio = energy(bass, .020)/(mid+floor)
    sharp_ratio = energy(high, .014)/(mid+floor)
    bass_gain = .43+.53*np.clip((bass_ratio-.65)/1.35, 0, 1)
    sharp_gain = .28+.63*np.clip((sharp_ratio-.30)/.95, 0, 1)
    return (carrier - gaussian_filter1d(bass_gain, .006*RATE)*bass
            - gaussian_filter1d(sharp_gain, .006*RATE)*high)


def clarity(retained):
    """Tame low rumble and sibilant peaks, then restore presence in soft speech."""
    low = band(retained, 115, "lowpass")
    highs = band(retained, 4100, "highpass")
    speech = band(retained, (850, 2650), "bandpass")
    content = retained-.70*low-.29*highs+.24*speech
    level = energy(content, .060)
    ref = max(np.percentile(level, 84), 1e-8)
    position = level/ref
    lift = np.clip((position-.08)/.24, 0, 1) * np.clip((1.35-position)/.83, 0, 1)
    cut = np.clip((position-1.1)/1.7, 0, 1)
    gain = gaussian_filter1d(1 + .45*lift - .16*cut, .018*RATE)
    return gain*content


def limit(wave, peak):
    """Transparent look-ahead peak control for short peaks."""
    envelope = maximum_filter1d(np.abs(wave), size=round(.012*RATE))
    design = np.minimum(1, peak/np.maximum(envelope, 1e-9))
    gain = np.minimum(design, gaussian_filter1d(design, .004*RATE))
    return wave*gain


def presentation_mix(mix, target, others, carrier, boost_db, *, coherent=False):
    """Cancel the target digitally, then protect and clarify the other two voices."""
    retained = sum(others)
    target_level = energy(target, .062)
    keep_level = np.sqrt(sum(energy(other, .062)**2 for other in others))
    ref = max(np.percentile(keep_level, 88), 1e-8)
    dominance = target_level**2/(target_level**2+keep_level**2+1e-12)
    target_gate = gaussian_filter1d(np.clip((dominance-.34)/.53, 0, 1), .021*RATE)
    # The negative target term is the sample-aligned digital anti-wave.
    cancelled = mix-target
    residual = cancelled * (1-.83*target_gate)
    protection = gaussian_filter1d(np.clip((.62-dominance)/.44, 0, 1), .020*RATE)
    clean = residual+protection*(clarity(retained)-retained)
    level = energy(clean, .055)
    loudness_window = .53+.47*np.clip((1.85-level/ref)/1.27, 0, 1)
    boost = (10**(boost_db/20)-1)*protection*loudness_window
    enhanced = clean*(1+gaussian_filter1d(boost, .018*RATE))

    activity = np.clip((target_level/max(np.percentile(target_level, 90), 1e-8)-.07)/.22, 0, 1)
    masker_gate = gaussian_filter1d(activity*target_gate**2, .024*RATE)
    layer = (.48 if coherent else .29)*soften(carrier)*masker_gate
    # Keep replacement below the target and duck it when the retained voices speak.
    layer_budget = ((.31 if coherent else .24)*target_level/(1+2.7*keep_level/ref))
    layer_gain = np.minimum(1, layer_budget/np.maximum(energy(layer, .075), 1e-9))
    layer *= gaussian_filter1d(layer_gain, .013*RATE)
    return enhanced+layer, clean+layer, enhanced
