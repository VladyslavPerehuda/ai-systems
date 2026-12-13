import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_catalogue import references


def main():
    refs = references(Path(sys.argv[1]))
    for folder in map(Path, sys.argv[2:]):
        total_ref = total_est = total_common = 0
        print(folder.name)
        for name, ref in refs.items():
            file = folder / f'{name}.json'
            if not file.exists():
                continue
            lo, hi = ref['span']
            est = [n['midi'] for n in json.loads(file.read_text(encoding='utf-8'))['result']['notes'] if lo < n['start'] < hi]
            want, got = collections.Counter(m for _, _, m in ref['notes']), collections.Counter(est)
            common = sum(min(want[k], got[k]) for k in want)
            total_ref, total_est, total_common = total_ref + len(ref['notes']), total_est + len(est), total_common + common
            print(f'  {name[:46]:46} found {common / len(ref["notes"]):.3f}  right {common / len(est):.3f}')
        print(f'  total: found {total_common / total_ref:.3f} of the score\'s keys, {total_common / total_est:.3f} of the model\'s keys are right')


if __name__ == '__main__':
    main()
