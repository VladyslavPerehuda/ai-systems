import argparse
import csv
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import soundfile
import soxr

from melscale import install as install_melscale

install_melscale()

import torch

torch._C._jit_set_profiling_executor(False)
torch._C._jit_set_profiling_mode(False)


def pick_device(name='auto'):
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return name


def load_model(device='cpu'):
    import importlib.resources as resources
    import moduleconf

    base = resources.files('transkun') / 'pretrained'
    conf = moduleconf.parseFromFile(str(base / '2.0.conf'))
    model = conf['Model'].module.TransKun(conf=conf['Model'].config)
    checkpoint = torch.load(str(base / '2.0.pt'), map_location='cpu')
    model.load_state_dict(checkpoint.get('best_state_dict', checkpoint.get('state_dict')), strict=False)
    model.to(device)
    model.eval()
    return model


def read_audio(path, rate):
    audio, source_rate = soundfile.read(path, dtype='float32', always_2d=True)
    if audio.shape[1] > 2:
        audio = audio.mean(axis=1, keepdims=True)
    if source_rate != rate:
        audio = soxr.resample(audio, source_rate, rate, quality='HQ')
    return np.ascontiguousarray(audio, dtype=np.float32)


def separate_piano(path, work):
    try:
        from audio_separator.separator import Separator
    except ImportError:
        raise SystemExit('Для режиму mix потрібен audio-separator: pip install "audio-separator[cpu]"')
    separator = Separator(output_dir=str(work), model_file_dir=str(Path(__file__).parent / 'models'),
                          output_format='WAV', output_single_stem='Piano', use_soundfile=True)
    separator.load_model(model_filename='BS-Roformer-SW.ckpt')
    outputs = separator.separate(path)
    piano = [o for o in outputs if 'piano' in Path(o).name.lower()]
    if not piano:
        raise SystemExit('Модель розділення не повернула партію піаніно')
    found = Path(piano[0])
    return str(found if found.is_absolute() else work / found)


def transcribe(model, audio):
    device = next(model.parameters()).device
    with torch.no_grad():
        events = model.transcribe(torch.from_numpy(audio).to(device), discardSecondHalf=False)
    notes, pedal = [], []
    for e in events:
        start, end = max(0.0, round(float(e.start), 4)), round(float(e.end), 4)
        if e.pitch == -64:
            pedal.append({'start': start, 'end': end})
        elif 21 <= e.pitch <= 108:
            velocity = int(max(1, min(127, round(float(e.velocity)))))
            notes.append({'start': start, 'end': max(start, end), 'midi': int(e.pitch), 'velocity': velocity})
    notes.sort(key=lambda n: (n['start'], n['midi']))
    return notes, pedal


def write_midi(notes, pedal, path):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(resolution=960)
    piano = pretty_midi.Instrument(program=0, name='Piano')
    for n in notes:
        piano.notes.append(pretty_midi.Note(velocity=n['velocity'], pitch=n['midi'], start=n['start'], end=n['end']))
    for p in pedal:
        piano.control_changes.append(pretty_midi.ControlChange(64, 127, p['start']))
        piano.control_changes.append(pretty_midi.ControlChange(64, 0, p['end']))
    midi.instruments.append(piano)
    midi.write(str(path))


def log_run(path, row):
    new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Транскрипція запису піаніно в ноти')
    parser.add_argument('audio')
    parser.add_argument('--mode', choices=['solo', 'mix'], default='solo',
                        help='solo: тільки піаніно; mix: пісня з іншими інструментами')
    parser.add_argument('--out', default=None, help='папка для результатів (за замовчуванням поруч із записом)')
    parser.add_argument('--device', default='auto', help='auto (відеокарта, якщо є), cpu або cuda')
    args = parser.parse_args()
    device = pick_device(args.device)

    source = Path(args.audio)
    out = Path(args.out) if args.out else source.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = out / source.stem
    started = time.time()

    t = time.time()
    model = load_model(device)
    load_s = time.time() - t

    t = time.time()
    path = str(source)
    if args.mode == 'mix':
        print('Відокремлюю піаніно від інших інструментів')
        path = separate_piano(path, out)
    separate_s = time.time() - t

    print('Розпізнаю ноти')
    t = time.time()
    audio = read_audio(path, model.fs)
    seconds = audio.shape[0] / model.fs
    notes, pedal = transcribe(model, audio)
    transcribe_s = time.time() - t

    if not notes:
        raise SystemExit('У записі не знайдено нот піаніно')

    write_midi(notes, pedal, stem.with_suffix('.mid'))
    stem.with_suffix('.json').write_text(json.dumps({'notes': notes, 'pedal': pedal, 'seconds': seconds}),
                                         encoding='utf-8')

    total_s = time.time() - started
    log_run(out / 'runs.csv', {
        'date': datetime.now().isoformat(timespec='seconds'),
        'file': source.name,
        'mode': args.mode,
        'device': device,
        'audio_s': round(seconds, 1),
        'notes': len(notes),
        'load_s': round(load_s, 1),
        'separate_s': round(separate_s, 1),
        'transcribe_s': round(transcribe_s, 1),
        'total_s': round(total_s, 1),
    })
    print(f'{len(notes)} нот, {len(pedal)} натискань педалі, запис {seconds:.0f} с, '
          f'розпізнавання {transcribe_s:.0f} с, усього {total_s:.0f} с')
    print(f'Результат: {stem}.mid, {stem.name}.json')


if __name__ == '__main__':
    main()
