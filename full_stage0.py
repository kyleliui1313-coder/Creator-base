"""Run full LDraw Stage 0A. Restart in the same folder to reuse completed parts."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path('data/raw/ldraw')
DATA = Path('data/full0a')
OUT = Path('runs/parity_pr3')


def process(item):
    from prepare_ldraw import build
    i, path = item
    name = path.stem
    row = dict(part=name, family=re.split('[^0-9]', name)[0] or name)
    try:
        with path.open(encoding='utf8', errors='replace') as f:
            title = f.readline()
            header = f.read(1024)
        if not re.search(r'!LDRAW_ORG Part (UPDATE|ORIGINAL)', header):
            row['error'] = 'not a standalone part'
        elif 'Pattern' in title or 'Sticker' in title or title.startswith(('0 ~', '0 =')):
            row['error'] = 'decoration or redirect'
        else:
            row['agreement'] = build(path, ROOT, DATA, i, row)
    except (ValueError, ArithmeticError, IndexError, RuntimeError) as exc:
        row['error'] = str(exc)
    return row


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    journal = DATA / 'progress.jsonl'
    paths = sorted((ROOT/'parts').glob('*.dat'))
    rows = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            r = json.loads(line)
            rows[r['part']] = r
    pending = [(i,p) for i,p in enumerate(paths) if p.stem not in rows]
    print('parts', len(paths), 'pending', len(pending))
    if pending:
        with ProcessPoolExecutor(6) as pool, journal.open('a') as log:
            for row in pool.map(process, pending, chunksize=4):
                rows[row['part']] = row
                print(json.dumps(row), file=log, flush=True)
                if len(rows) % 200 == 0:
                    print('screened', len(rows), 'passed', sum('agreement' in r for r in rows.values()))
    seen = {}
    for row in rows.values():
        if 'agreement' in row:
            key = row['geometry']
            if key in seen:
                del row['agreement']
                row['error'] = 'duplicate of ' + seen[key]
            else:
                seen[key] = row['part']
    (DATA/'manifest.json').write_text(json.dumps(list(rows.values()), indent=2))
    print('unique approved', len(seen))
    if len(seen) < 100:
        raise RuntimeError('Check input and rejection reasons')
    args = [sys.executable, '-u', 'train_ldraw.py', '--data', str(DATA),
            '--run', str(OUT), '--epochs', '20']
    if (OUT/'last.pt').exists():
        args.append('--resume')
    subprocess.run(args, check=True)


if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
    main()
