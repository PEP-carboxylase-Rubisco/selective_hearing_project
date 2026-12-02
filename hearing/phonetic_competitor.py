"""Causal playback of phonologically selected Mandarin competitors at 16 kHz.

An upstream recognizer supplies numbered syllables once committed. This module
schedules new audio from that moment; it never edits already emitted samples.
"""
from collections import deque

import numpy as np
from scipy.signal import lfilter

RATE = 16000
TONES = {1:(4,4,4),2:(-3,0,5),3:(0,-5,0),4:(5,0,-6)}
FORMANTS = {"a":(760,1250,2550),"an":(650,1450,2600),
            "ang":(700,1150,2500),"en":(480,1550,2550),"eng":(480,1250,2450)}
ONSETS = {"m":.036,"b":.013,"p":.060,"d":.014,"t":.064,
          "g":.018,"k":.072}


def rival(initial, final, tone, mode):
    if mode=="tone":
        return initial,final,{1:4,2:4,3:2,4:2}[tone]
    if mode=="phone":
        onsets = dict(b="p",p="b",d="t",t="d",g="k",k="g")
        finals = dict(an="ang",ang="an",en="eng",eng="en")
        if initial in onsets:
            return onsets[initial],final,tone
        if final in finals:
            return initial,finals[final],tone
    raise ValueError("No supported competitor for this syllable and mode")


def synthesize(initial, final, tone, pitch=165., duration=.30, *,
               tone_depth=1., onset_level=1.):
    """Source/filter synthesis with idealized pitch, onset and rime parameters."""
    if initial not in ONSETS or final not in FORMANTS or tone not in TONES:
        raise ValueError("Unsupported onset, rime or tone")
    if not 90<=pitch<=260 or not .10<=duration<=.42:
        raise ValueError("Pitch or duration outside prototype range")
    if not 0 <= tone_depth <= 1 or not 0 <= onset_level <= 1:
        raise ValueError("Tone depth and onset level must be between 0 and 1")
    n = round(duration*RATE)
    u = np.linspace(0,1,n)
    f0 = pitch*2**(tone_depth*np.interp(u,[0,.5,1],TONES[tone])/12)
    phase = np.cumsum(2*np.pi*f0/RATE)
    harmonics = min(18, int((RATE/2-100)/max(f0)))
    pulse = sum(np.sin(h*phase)/h for h in range(1,harmonics+1))
    onset = round(min(ONSETS[initial],.4*duration)*RATE)
    tail = round(min(.055,.24*duration)*RATE) if final.endswith(("n","ng")) else 0
    vowel = pulse.copy()
    for center,bandwidth in zip(FORMANTS[final],(115,140,200)):
        radius = np.exp(-np.pi*bandwidth/RATE)
        vowel = lfilter([1-radius], [1,-2*radius*np.cos(2*np.pi*center/RATE),radius**2],vowel)
    vowel /= max(np.max(np.abs(vowel)),1e-9)
    t = np.arange(onset)/RATE
    if initial=="m":
        start = .24*np.sin(phase[:onset])
    else:
        noise = np.random.default_rng(47).normal(size=onset)
        center = {"b":900,"p":900,"d":2900,"t":2900,"g":1800,"k":1800}[initial]
        radius = .77
        start = lfilter([.12],[1,-2*radius*np.cos(2*np.pi*center/RATE),radius**2],noise)
        start *= np.exp(-t/.024)
    blend = np.clip((np.arange(n)-onset+64)/128,0,1)
    prefix = np.pad(onset_level*start,(0,n-onset))
    vowel = vowel*blend+prefix*(1-blend)
    if tail:
        w = np.linspace(0,1,tail)
        vowel[-tail:] = (1-w)*vowel[-tail:]+w*.26*np.sin(phase[-tail:])
    fade = np.minimum(1,np.minimum(np.arange(n),np.arange(n)[::-1])/128)
    return vowel*fade


class Stream:
    """Serial event queue with bounded backlog and frame-sized audio output."""
    def __init__(self):
        self.queue = deque()

    def submit(self, initial, final, tone, mode="tone"):
        if self.queue:
            return False
        self.queue.append(synthesize(*rival(initial,final,tone,mode)))
        return True

    def render(self, samples):
        y = np.zeros(samples)
        if self.queue:
            item = self.queue.popleft()
            count = min(samples,len(item))
            y[:count] = item[:count]
            if count<len(item):
                self.queue.appendleft(item[count:])
        return y
