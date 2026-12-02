"""Sparse, tone-specific masking scheduled against a transcript at 16 kHz."""
import numpy as np

from .mandarin_phones import boundaries, split_pinyin
from .masking import contours
from .phonetic_competitor import RATE, FORMANTS, ONSETS, TONES, rival, synthesize


def sentence_events(voice, tokens, offset=0):
    """Estimate syllable boundaries from energy troughs and known token count."""
    hop = RATE//100
    n = len(voice)//hop
    if n < len(tokens) or not tokens:
        return
    power = np.mean(voice[:n*hop].reshape(n, hop)**2,axis=1)
    if not np.any(power):
        return
    active = np.flatnonzero(power > .015*power.max())
    start,end = active[0],active[-1]+1
    if end-start < len(tokens):
        return
    edges = np.asarray(boundaries(np.sqrt(power[start:end]),len(tokens)))+start
    for token,left,right in zip(tokens,edges[:-1],edges[1:]):
        yield offset+int(left)*hop,offset+int(right)*hop,token


def render_mask(reference, events, allowed, *, target_gain, ratio=.60, duty=.22):
    """Return same-tone and rival masks with identical event windows and RMS.

    reference and allowed use undelayed capture coordinates. Caller controls
    allowed using estimated speech activity or (in an offline pilot) labels.
    """
    same = np.zeros_like(reference)
    changed = np.zeros_like(reference)
    selected = []
    spacing = round(.60*RATE)
    earliest = 0
    budget = int(duty*np.count_nonzero(allowed))
    peak_reference = np.max(np.abs(reference))
    for start,end,token in events:
        initial,final,tone = split_pinyin(token)
        if initial not in ONSETS or final not in FORMANTS or tone not in TONES:
            continue
        end = min(end,start+int(.42*RATE))
        size = end-start
        if start<earliest or size<.10*RATE or size>budget or not allowed[start:end].all():
            continue
        chunk = reference[start:end]
        if np.linalg.norm(chunk)/np.sqrt(size)<.045*peak_reference:
            continue
        f0,_,pitch = contours(chunk)
        if not f0.any():
            continue
        pitch = float(np.clip(pitch,90,260))
        competitor = rival(initial,final,tone,"tone")
        waves = [synthesize(*identity,pitch=pitch,duration=size/RATE)
                 for identity in ((initial,final,tone),competitor)]
        # Both variants share gain calibration and support.
        level = target_gain*ratio*np.linalg.norm(chunk)
        for destination,wave in zip((same,changed),waves):
            destination[start:end] = wave*(level/np.linalg.norm(wave))
        assert np.isclose(np.linalg.norm(same[start:end]),np.linalg.norm(changed[start:end]))
        selected.append((start,end,token,int(competitor[2]),pitch))
        budget -= size
        earliest = end+spacing
    return same,changed,selected
