"""Transcript-guided Mandarin source/filter masking at 16 kHz (offline research).
Boundaries are estimated from energy and periodic voicing, not forced alignment.
"""
import re

import numpy as np
from scipy.signal import stft, istft
from scipy.ndimage import gaussian_filter1d
from .masking import harmonic_masker

INITIALS = "zh ch sh b p m f d t n l g k h j q x z c s r".split()
FRICATIVES = set("f h x sh s r".split())


def split_pinyin(token):
    match = re.fullmatch(r"([a-züv:]+)([0-5])", token.lower())
    if not match:
        raise ValueError(f"Expected numbered pinyin, got {token!r}")
    spelling, tone = match.groups()
    spelling = spelling.replace("u:", "v").replace("ü", "v")
    initial = next((c for c in INITIALS if spelling.startswith(c)), "")
    final = spelling[len(initial):]
    if spelling.startswith("y"):
        final = {"yi":"i","yin":"in","ying":"ing","you":"iou"}.get(
            spelling, "v"+spelling[2:] if spelling.startswith("yu") else "i"+spelling[1:])
    elif spelling.startswith("w"):
        final = "u" if spelling=="wu" else "u"+spelling[1:]
    elif initial in ("j","q","x") and final.startswith("u"):
        final = "v"+final[1:]
    final = {"iu":"iou","ui":"uei","un":"uen"}.get(final,final)
    return initial, final, int(tone)


def boundaries(energy, count):
    """Dynamic programming: prefer energy troughs with a soft duration prior."""
    if count < 1 or len(energy) < count:
        raise ValueError("Insufficient frames for transcript")
    n = len(energy)
    duration = n/count
    cost = np.full(n+1,np.inf)
    cost[0] = 0
    back = np.zeros((count+1,n+1),dtype=int)
    envelope = np.r_[energy/(np.max(energy)+1e-12),0.]
    for k in range(1,count+1):
        updated = np.full_like(cost,np.inf)
        for end in range(k,n-(count-k)+1):
            start = np.arange(max(k-1,end-int(np.ceil(3*duration))),end)
            score = cost[start] + ((end-start)/duration-1)**2
            best = np.argmin(score)
            updated[end] = score[best]+envelope[end]
            back[k,end] = start[best]
        cost = updated
    edges = [n]
    for k in range(count,0,-1):
        edges.append(back[k,edges[-1]])
    return edges[::-1]


def model(x, pinyin, initial_shift=.18, final_shift=.14, tone_weight=.25,
          edits=None, phone_tokens=None):
    """Return equal-RMS competitor and approximate syllable timing.
    edits maps zero-based syllable index to (initial_shift, final_shift).
    Positive shifts raise the local spectral envelope. Zero preserves it.
    """
    x = np.asarray(x,dtype=float)
    phones = [split_pinyin(t) for t in pinyin]
    if phone_tokens is not None:
        if len(phone_tokens) != 2*len(phones):
            raise ValueError("Expected one THCHS onset/final pair per syllable")
        phones = [(phones[i][0],re.sub(r"[0-5]$","",phone_tokens[2*i+1]),phones[i][2])
                  for i in range(len(phones))]
    hz, time, z = stft(x,fs=16000,nperseg=512,noverlap=352)
    amplitude = abs(z)
    low = np.linalg.norm(amplitude[(hz>=200)&(hz<2000)],axis=0)
    high = np.linalg.norm(amplitude[hz>=2500],axis=0)
    active = np.flatnonzero(low+high > .035*np.max(low+high))
    if len(active)<len(phones) or not phones:
        raise ValueError("Missing speech or invalid transcript")
    first,last = active[0],active[-1]+1
    edges = np.asarray(boundaries(low[first:last],len(phones)))+first
    smooth = gaussian_filter1d(np.log(amplitude+1e-8),4,axis=0)
    weight = np.zeros(len(time))
    timing = []
    for i,(start,end) in enumerate(zip(edges[:-1],edges[1:])):
        onset,final,tone = phones[i]
        a,b = (edits or {}).get(i,(initial_shift,final_shift))
        # Search the first half for onset of low-band vowel energy.
        stop = min(end,start+max(1,(end-start)//2))
        candidates = np.flatnonzero((low[start:stop]>.45*max(low[start:end])) &
                                    (low[start:stop]>high[start:stop]))
        cut = start if not onset else (start+int(candidates[0]) if candidates.size else stop)
        if onset and end-start >= 3:
            cut = min(end-1,max(start+1,cut))
        weight[start:cut] = a*(1 if onset in FRICATIVES else .7)
        # Opposite warp for front-vowel cues vs other finals.
        weight[cut:end] = b*(-1 if final.startswith(("i","v")) else 1)
        timing.append((i,pinyin[i],onset,final,tone,time[start],time[min(cut,len(time)-1)],
                       min(len(x)/16000,time[end-1]+.01)))
    modified = np.empty_like(z)
    for k,w in enumerate(gaussian_filter1d(weight,1)):
        shifted = np.interp(hz/(1+w),hz,smooth[:,k])
        modified[:,k] = z[:,k]*np.exp(np.clip(shifted-smooth[:,k],-2,2))
    speech = istft(modified,fs=16000,nperseg=512,noverlap=352)[1][:len(x)]
    # Short within-syllable reversal reduces direct coherent reinforcement.
    for start,end in zip(edges[:-1],edges[1:]):
        a,b = min(len(x),start*160),min(len(x),end*160)
        part = speech[a:b].copy()
        fade = np.minimum(1,np.minimum(np.arange(len(part)),np.arange(len(part))[::-1])/80)
        speech[a:b] += fade*(part[::-1]-part)
    result = speech + tone_weight*harmonic_masker(x) if tone_weight else speech
    return result*np.linalg.norm(x)/max(np.linalg.norm(result),1e-12),timing
