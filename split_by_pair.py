#!/usr/bin/env python3
"""Split the rand-repair dataset so no shoe pair is in both train and val.

Step 1:  python split_by_pair.py propose
         Guesses pair IDs from photo timestamps and writes pairs.csv.
         Open it, check the guesses, and fix pair_id where they are wrong.
Step 2:  python split_by_pair.py apply
         Reads pairs.csv and builds data/resoles_bypair/{train,val}/{label}/.

Source photos come from data/normal and data/rand_repaired.
data/resoles is never changed.
"""
import argparse
import csv
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

DATA = Path('data')
LABELS = ['normal', 'rand_repaired']
MANIFEST = Path('pairs.csv')
OUT = DATA / 'resoles_bypair'
OLD_SPLIT = DATA / 'resoles'
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
TS_RE = re.compile(r'PXL_(\d{8})_(\d{6})(\d{3})')
FIELDS = ['file', 'label', 'session', 'time', 'pair_id']


def timestamp(name):
    m = TS_RE.search(name)
    if not m:
        return None
    day, hms, ms = m.groups()
    t = datetime.strptime(day + hms, '%Y%m%d%H%M%S')
    return t.replace(microsecond=int(ms) * 1000)


def images(folder):
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]


# ---------------------------------------------------------------- propose
def propose(args):
    if MANIFEST.exists() and not args.force:
        sys.exit(f'{MANIFEST} already exists and may hold your edits. '
                 f'Use --force to overwrite it.')

    rows = []
    for label in LABELS:
        files = images(DATA / label)
        dated = sorted((p for p in files if timestamp(p.name)), key=lambda p: timestamp(p.name))
        undated = [p for p in files if not timestamp(p.name)]

        n, prev = 0, None
        for p in dated:
            t = timestamp(p.name)
            # New pair when the gap since the previous photo is too long
            if prev is None or (t - prev).total_seconds() > args.gap:
                n += 1
            prev = t
            rows.append(dict(file=p.name, label=label, session=t.strftime('%Y-%m-%d'),
                             time=t.strftime('%H:%M:%S'), pair_id=f'{label}_{n:03d}'))
        for p in undated:
            n += 1
            rows.append(dict(file=p.name, label=label, session='unknown', time='',
                             pair_id=f'{label}_{n:03d}'))
            print(f'  ! no timestamp in {label}/{p.name}: given its own pair_id, please fix')

    with MANIFEST.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # Warn about photos in the old split that are missing from the sources
    src = {(r['label'], r['file']) for r in rows}
    if OLD_SPLIT.exists():
        old = {(p.parent.name, p.name) for p in OLD_SPLIT.glob('*/*/*')
               if p.suffix.lower() in IMG_EXTS}
        missing = sorted(old - src)
        if missing:
            print(f'\n  ! {len(missing)} photos are in {OLD_SPLIT} but not in data/<label>/:')
            for label, name in missing[:20]:
                print(f'      {label}/{name}')
            print('    Copy them into data/<label>/ and run propose again if they should be used.')

    pairs = defaultdict(list)
    for r in rows:
        pairs[r['pair_id']].append(r)
    print(f'\nWrote {MANIFEST}: {len(rows)} photos, {len(pairs)} guessed pairs (gap > {args.gap}s = new pair)\n')
    for pid, rs in pairs.items():
        print(f'  {pid}: {len(rs):3d} photos  {rs[0]["session"]} {rs[0]["time"]}-{rs[-1]["time"]}')
    session_report(rows)
    print(f'\nNext: check pair_id in {MANIFEST} (merge or split pairs as needed), '
          f'then run: python split_by_pair.py apply')


# ------------------------------------------------------------------ apply
def apply(args):
    if not MANIFEST.exists():
        sys.exit(f'{MANIFEST} not found. Run: python split_by_pair.py propose')
    rows = list(csv.DictReader(MANIFEST.open()))

    # Validate
    errors = []
    pair_labels = defaultdict(set)
    for r in rows:
        if not (DATA / r['label'] / r['file']).exists():
            errors.append(f'missing file: {r["label"]}/{r["file"]}')
        pair_labels[r['pair_id']].add(r['label'])
    for pid, labs in pair_labels.items():
        if len(labs) > 1:
            errors.append(f'pair {pid} has more than one label: {sorted(labs)}')
    if errors:
        sys.exit('Fix pairs.csv first:\n  ' + '\n  '.join(errors))

    key = 'pair_id' if args.group_by == 'pair' else 'session'
    groups = [r[key] for r in rows]
    y = [r['label'] for r in rows]
    n_splits = max(2, round(1 / args.val_frac))
    for label in LABELS:
        n = len({g for g, l in zip(groups, y) if l == label})
        if n < n_splits:
            print(f'  ! only {n} {key}s labelled {label}; the val share will be uneven')

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    _, val_idx = next(sgkf.split(rows, y, groups))
    val_idx = set(val_idx)
    for i, r in enumerate(rows):
        r['split'] = 'val' if i in val_idx else 'train'

    if {r['label'] for r in rows if r['split'] == 'val'} != set(LABELS):
        sys.exit('Val ended up with only one class. Try another --seed or a larger --val-frac.')

    # Build the output (only ever deletes our own output folder)
    if OUT.exists():
        if not args.force:
            sys.exit(f'{OUT} already exists. Use --force to rebuild it.')
        shutil.rmtree(OUT)
    for r in rows:
        dst = OUT / r['split'] / r['label'] / r['file']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA / r['label'] / r['file'], dst)

    # Report
    print(f'\nBuilt {OUT} (grouped by {key}, val_frac={args.val_frac}, seed={args.seed})\n')
    print(f'  {"split":6} {"label":14} {"photos":>6} {"pairs":>6}')
    for split in ['train', 'val']:
        for label in LABELS:
            rs = [r for r in rows if r['split'] == split and r['label'] == label]
            print(f'  {split:6} {label:14} {len(rs):6d} {len({r["pair_id"] for r in rs}):6d}')

    leaked = ({r['pair_id'] for r in rows if r['split'] == 'train'}
              & {r['pair_id'] for r in rows if r['split'] == 'val'})
    print(f'\n  pairs in both train and val: {len(leaked)}')
    session_report(rows, by_split=True)
    print(f"\nNext: in main.py set data_dir = '{OUT}' and delete model_ft.pt "
          f'(otherwise main.py loads the old weights and skips training).')


# ----------------------------------------------------------------- report
def session_report(rows, by_split=False):
    """Show label counts per session and flag sessions that contain only one label."""
    print('\nPer session (one label only = the model can learn the background instead of the repair):')
    sessions = defaultdict(list)
    for r in rows:
        sessions[r['session']].append(r)
    for s in sorted(sessions):
        rs = sessions[s]
        counts = Counter(r['label'] for r in rs)
        flag = '   <- one label only' if len(counts) == 1 else ''
        line = '  '.join(f'{l}={counts.get(l, 0)}' for l in LABELS)
        if by_split:
            splits = Counter(r['split'] for r in rs)
            line += f'   train={splits.get("train", 0)} val={splits.get("val", 0)}'
        print(f'  {s}: {line}{flag}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('propose', help='guess pairs from timestamps and write pairs.csv')
    p.add_argument('--gap', type=float, default=30,
                   help='seconds between photos that start a new pair (default 30)')
    p.add_argument('--force', action='store_true', help='overwrite an existing pairs.csv')
    p.set_defaults(func=propose)

    a = sub.add_parser('apply', help='build the split from pairs.csv')
    a.add_argument('--val-frac', type=float, default=0.2)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--group-by', choices=['pair', 'session'], default='pair',
                   help="'session' keeps whole photo sessions together (stricter)")
    a.add_argument('--force', action='store_true', help=f'rebuild an existing {OUT}')
    a.set_defaults(func=apply)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()