"""Run from the repo root: python -m hearing.lo2h enroll Alice stereo.wav registry/
python -m hearing.lo2h split mix.wav registry/ results/neural --target Alice
Models default to external/LookOnceToHear/runs/{embed,tsh}/best.ckpt.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from .masking import selective_mix
from .channel_control import remix

UPSTREAM = Path(__file__).resolve().parents[1]/'external'/'LookOnceToHear'


def network(name, runs):
    checkpoint = runs/name/'best.ckpt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained weights required: {checkpoint}")
    sys.path.insert(0, str(UPSTREAM))
    from src.ts_hear_test import load_model
    from src.utils import Params
    return load_model(Params(UPSTREAM/'configs'/f'{name}.json'),str(checkpoint.parent),'cpu')


def stereo(path):
    import soundfile as sf
    import torch
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != 16000 or x.shape[1]!=2 or not np.isfinite(x).all() or not len(x):
        raise ValueError("Expected a finite, nonempty binaural 16 kHz file")
    return torch.from_numpy(x.T.copy())[None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=UPSTREAM/'runs')
    commands = parser.add_subparsers(dest='command', required=True)
    enroll = commands.add_parser('enroll')
    enroll.add_argument('person')
    enroll.add_argument('audio')
    split = commands.add_parser('split')
    split.add_argument('audio')
    for sub in [enroll, split]:
        sub.add_argument('registry', type=Path)
    split.add_argument('out', type=Path)
    split.add_argument('--target', help='Speaker ID to confuse')
    split.add_argument('--enhance', help='Speaker ID to enhance')
    args = parser.parse_args()
    model = network('embed' if args.command=='enroll' else 'tsh',args.runs)
    import torch
    with torch.inference_mode():
        x = stereo(args.audio)
        if args.command=='enroll':
            if not args.person.isidentifier():
                parser.error("Use a simple person ID")
            vector = model.model(x).reshape(-1).numpy()
            if vector.size != 256 or not np.isfinite(vector).all():
                raise ValueError("Invalid enrollment")
            args.registry.mkdir(parents=True, exist_ok=True)
            with (args.registry/(args.person+'.npy')).open('xb') as f:
                np.save(f, vector)
            return
        channels = {}
        for file in sorted(args.registry.glob('*.npy')):
            vector = torch.from_numpy(np.load(file, allow_pickle=False)).float().reshape(1,1,256)
            # Preserve one common listening ear across registered targets.
            channels[file.stem] = model(x, vector)[0,0].numpy()
        try:
            controlled = remix(channels,confuse=args.target,enhance=args.enhance)
        except ValueError as error:
            parser.error(str(error))
        args.out.mkdir(parents=True,exist_ok=True)
        outputs = {f'channel_{k}': v for k,v in channels.items()}
        if args.target is not None:
            outputs["attenuated"], outputs["masked"] = selective_mix(channels, args.target)
        outputs["controlled"] = controlled
        gain = .95/max(1.,max(np.max(abs(y)) for y in outputs.values()))
        for key,y in outputs.items():
            wavfile.write(args.out/(key+'.wav'),16000,(y*gain*32767).round().astype('<i2'))


if __name__=='__main__':
    main()
