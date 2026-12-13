import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

SOLUTION = Path(__file__).resolve().parents[2] / 'solution'
sys.path.insert(0, str(SOLUTION))

import numpy as np
import soundfile
import soxr


def read_mono(path, rate):
    audio, source_rate = soundfile.read(str(path), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if source_rate != rate:
        audio = soxr.resample(audio, source_rate, rate, quality='HQ')
    return np.ascontiguousarray(audio, dtype=np.float32)


class Transkun:
    def __init__(self, device):
        import transcribe as t
        self.t = t
        self.model = t.load_model(device)

    def __call__(self, path):
        audio = self.t.read_audio(str(path), self.model.fs)
        notes, pedal = self.t.transcribe(self.model, audio)
        return notes, pedal, audio.shape[0] / self.model.fs


class ByteDance:
    def __init__(self, device):
        from piano_transcription_inference import PianoTranscription, sample_rate
        self.rate = sample_rate
        checkpoint = SOLUTION / 'models' / 'note_F1=0.9677_pedal_F1=0.9186.pth'
        self.model = PianoTranscription(device=device, checkpoint_path=str(checkpoint))

    def __call__(self, path):
        audio = read_mono(path, self.rate)
        out = self.model.transcribe(audio, None)
        notes = [{'start': round(float(e['onset_time']), 4), 'end': round(float(e['offset_time']), 4),
                  'midi': int(e['midi_note']), 'velocity': int(e['velocity'])} for e in out['est_note_events']]
        pedal = [{'start': round(float(e['onset_time']), 4), 'end': round(float(e['offset_time']), 4)}
                 for e in out['est_pedal_events']]
        notes.sort(key=lambda n: (n['start'], n['midi']))
        return notes, pedal, len(audio) / self.rate


class BasicPitch:
    def __init__(self, device):
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model, predict
        self.model = Model(ICASSP_2022_MODEL_PATH)
        self.predict = predict

    def __call__(self, path):
        import librosa
        _, _, events = self.predict(str(path), self.model)
        notes = [{'start': round(float(s), 4), 'end': round(float(e), 4), 'midi': int(p),
                  'velocity': int(max(1, min(127, round(127 * float(a)))))} for s, e, p, a, _ in events]
        notes.sort(key=lambda n: (n['start'], n['midi']))
        return notes, [], librosa.get_duration(path=str(path))


MODELS = {'transkun': Transkun, 'bytedance': ByteDance, 'basicpitch': BasicPitch}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('recordings')
    parser.add_argument('--models', default='transkun,bytedance')
    parser.add_argument('--out', default=str(Path(__file__).parent))
    parser.add_argument('--device', default='cpu', help='cpu or cuda; results of cuda go to <model>-cuda')
    parser.add_argument('--only', default='', help='comma-separated recording names (without .mp3) to run')
    parser.add_argument('--warmup', action='store_true', help='one untimed run before the timed ones')
    args = parser.parse_args()

    files = sorted(p for p in Path(args.recordings).iterdir() if p.suffix == '.mp3')
    if args.only:
        files = [p for p in files if p.stem in args.only.split(',')]
    for name in args.models.split(','):
        folder = Path(args.out) / (name if args.device == 'cpu' else f'{name}-{args.device}')
        folder.mkdir(parents=True, exist_ok=True)
        todo = [p for p in files if not (folder / f'{p.stem}.json').exists()]
        if not todo:
            continue
        started = time.time()
        model = MODELS[name](args.device)
        print(f'{name}: model loaded on {args.device} in {time.time() - started:.1f} s', flush=True)
        if args.warmup:
            started = time.time()
            model(todo[0])
            print(f'{name}: warm-up run {time.time() - started:.1f} s', flush=True)
        for path in todo:
            started = time.time()
            notes, pedal, seconds = model(path)
            took = round(time.time() - started, 1)
            job = {'model': name, 'device': args.device, 'recording': path.name, 'took': took,
                   'result': {'notes': notes, 'pedal': pedal, 'seconds': round(seconds, 2)}}
            (folder / f'{path.stem}.json').write_text(json.dumps(job), encoding='utf-8')
            print(f'{name:10} {path.stem:60} {seconds:6.0f} s audio  {took:6.0f} s  {len(notes)} notes', flush=True)


if __name__ == '__main__':
    main()
