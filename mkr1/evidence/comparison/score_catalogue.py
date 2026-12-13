import csv
import json
import sys
from bisect import bisect_right
from pathlib import Path

import mir_eval
import numpy as np

TOLERANCES = (0.05, 0.1)


def seconds_at(points, tick):
    if tick <= points[0]['tick']:
        return points[0]['seconds']
    if tick >= points[-1]['tick']:
        return points[-1]['seconds']
    ticks = [p['tick'] for p in points]
    i = bisect_right(ticks, tick) - 1
    a, b = points[i], points[i + 1]
    return a['seconds'] + (tick - a['tick']) / (b['tick'] - a['tick']) * (b['seconds'] - a['seconds'])


def references(songs):
    out = {}
    for song_file in sorted(songs.glob('*/song.json')):
        song = json.loads(song_file.read_text(encoding='utf-8'))
        for arrangement in song['arrangements']:
            recording = arrangement.get('recording') or {}
            points = recording.get('points') or []
            score_file = song_file.parent / f"{arrangement['level']}.score.json"
            if not points or not score_file.exists():
                continue
            score = json.loads(score_file.read_text(encoding='utf-8'))
            first, last = points[0]['tick'], points[-1]['tick']
            notes = [(seconds_at(points, e['startTick']), seconds_at(points, e['startTick'] + e['durationTicks']), e['midi'])
                     for e in score['events'] if e['startTick'] > first and e['startTick'] + e['durationTicks'] < last]
            name = Path(recording['src']).stem
            out[name] = {'notes': notes, 'span': (seconds_at(points, first), seconds_at(points, last)),
                         'alignment': recording.get('alignment', '?')}
    return out


def arrays(notes):
    intervals = np.array([[s, max(e, s + 0.01)] for s, e, _ in notes]).reshape(-1, 2)
    pitches = mir_eval.util.midi_to_hz(np.array([m for _, _, m in notes], dtype=float))
    return intervals, pitches


def main():
    songs, folders = Path(sys.argv[1]), [Path(f) for f in sys.argv[2:]]
    refs = references(songs)
    rows, totals = [], {}
    for name, ref in refs.items():
        files = [f / f'{name}.json' for f in folders]
        if not all(f.exists() for f in files):
            continue
        ref_i, ref_p = arrays(ref['notes'])
        for folder, file in zip(folders, files):
            job = json.loads(file.read_text(encoding='utf-8'))
            lo, hi = ref['span']
            est = [(n['start'], n['end'], n['midi']) for n in job['result']['notes'] if lo < n['start'] < hi]
            est_i, est_p = arrays(est)
            row = {'recording': name, 'alignment': ref['alignment'], 'model': folder.name,
                   'ref_notes': len(ref_p), 'est_notes': len(est_p),
                   'audio_s': job['result']['seconds'], 'took_s': job['took']}
            t = totals.setdefault(folder.name, {'ref': 0, 'est': 0, 'audio': 0.0, 'took': 0.0})
            t['ref'] += len(ref_p)
            t['est'] += len(est_p)
            t['audio'] += job['result']['seconds']
            t['took'] += job['took']
            for tol in TOLERANCES:
                hits = len(mir_eval.transcription.match_notes(ref_i, ref_p, est_i, est_p, onset_tolerance=tol,
                                                              offset_ratio=None))
                ms = int(tol * 1000)
                row[f'hits_{ms}'] = hits
                row[f'f1_{ms}'] = round(2 * hits / (len(ref_p) + len(est_p)), 3)
                t[f'hits_{ms}'] = t.get(f'hits_{ms}', 0) + hits
            rows.append(row)

    with (Path(__file__).parent / 'catalogue_scores.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    models = [f.name for f in folders]
    print(f"{'recording':46} {'alignment':10} " + '  '.join(f'{m:>22}' for m in models))
    print(f"{'':46} {'':10} " + '  '.join(f"{'F1@50ms  F1@100ms':>22}" for _ in models))
    for name in dict.fromkeys(r['recording'] for r in rows):
        cells = {r['model']: r for r in rows if r['recording'] == name}
        line = '  '.join(f"{cells[m]['f1_50']:>13.3f} {cells[m]['f1_100']:>8.3f}" for m in models)
        print(f'{name[:46]:46} {cells[models[0]]["alignment"]:10} {line}')
    print()
    for m in models:
        t = totals[m]
        parts = []
        for tol in TOLERANCES:
            ms = int(tol * 1000)
            h = t[f'hits_{ms}']
            parts.append(f'{ms} ms: P {h / t["est"]:.3f} R {h / t["ref"]:.3f} F1 {2 * h / (t["ref"] + t["est"]):.3f}')
        print(f'{m}: ' + ' | '.join(parts) + f' | {t["took"] / t["audio"]:.2f} s per second of audio')


if __name__ == '__main__':
    main()
