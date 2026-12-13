import csv
import sys
from datetime import datetime
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi


def load(path):
    midi = pretty_midi.PrettyMIDI(path)
    notes = [n for i in midi.instruments if not i.is_drum for n in i.notes]
    notes.sort(key=lambda n: n.start)
    intervals = np.array([[n.start, max(n.end, n.start + 0.01)] for n in notes])
    pitches = np.array([440.0 * 2 ** ((n.pitch - 69) / 12) for n in notes])
    return intervals, pitches


def main():
    if len(sys.argv) != 3:
        raise SystemExit('Використання: python evaluate.py reference.mid transcription.mid')
    reference, estimate = sys.argv[1], sys.argv[2]
    ref_i, ref_p = load(reference)
    est_i, est_p = load(estimate)

    row = {'date': datetime.now().isoformat(timespec='seconds'), 'reference': Path(reference).name,
           'transcription': Path(estimate).name, 'ref_notes': len(ref_p), 'est_notes': len(est_p)}
    for tolerance in (0.05, 0.1):
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            ref_i, ref_p, est_i, est_p, onset_tolerance=tolerance, offset_ratio=None)
        ms = int(tolerance * 1000)
        row[f'precision_{ms}ms'] = round(p, 3)
        row[f'recall_{ms}ms'] = round(r, 3)
        row[f'f1_{ms}ms'] = round(f, 3)
        print(f'Допуск {ms} мс: точність {p:.3f}, повнота {r:.3f}, F1 {f:.3f}')

    log = Path(estimate).parent / 'evaluation.csv'
    new = not log.exists()
    with log.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == '__main__':
    main()
