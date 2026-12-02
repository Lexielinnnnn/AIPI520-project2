#!/usr/bin/env python3
"""Part B: build Part A handoff files from TOP's published Phase II benchmark.

No filtering and no relabeling: every Phase II trial TOP publishes is kept with
TOP's own label, split and phase. The script only reformats and checks.

Usage:
    git clone https://github.com/futianfan/clinical-trial-outcome-prediction.git top_repo
    python part_b/build_top_labels.py --top-repo top_repo
"""
import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

SPLIT_FILES = {'train': 'phase_II_train.csv', 'validation': 'phase_II_valid.csv', 'test': 'phase_II_test.csv'}
SAMPLE_SIZE = 50
SEED = 520
OUT = Path(__file__).resolve().parent


def load(top_repo):
    frames = []
    for split, name in SPLIT_FILES.items():
        df = pd.read_csv(top_repo / 'data' / name, dtype={'nctid': str})
        df['split'] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def check(df):
    df['nctid'] = df['nctid'].str.strip().str.upper()
    problems = []
    if not df['nctid'].str.fullmatch(r'NCT\d{8}').all():
        problems.append('invalid NCT IDs')
    if df['nctid'].duplicated().any():
        problems.append(f'duplicate IDs (incl. split overlap): {df.loc[df.nctid.duplicated(), "nctid"].tolist()[:10]}')
    if df['label'].isna().any() or not set(df['label'].unique()) <= {0, 1}:
        problems.append('labels not all 0/1')
    if df['phase'].isna().any():
        problems.append('missing TOP phase')
    if problems:
        raise SystemExit('TOP data failed checks: ' + '; '.join(problems))


def stratified_sample(df):
    """~50 IDs, every split x label cell represented, proportional otherwise."""
    cells = df.groupby(['split', 'label'])
    n = (cells.size() / len(df) * SAMPLE_SIZE).round().clip(lower=3).astype(int)
    parts = [g.sample(n=min(n[key], len(g)), random_state=SEED) for key, g in cells]
    return pd.concat(parts).sort_values('nctid')


def stats(df, commit):
    by_split = {}
    for split in SPLIT_FILES:
        s = df[df.split == split]
        by_split[split] = {
            'n': int(len(s)), 'n_success': int(s.label.sum()),
            'success_rate': round(float(s.label.mean()), 4),
            'top_phase': s.phase.value_counts().to_dict(),
        }
    return {
        'source': 'https://github.com/futianfan/clinical-trial-outcome-prediction',
        'commit': commit,
        'files': SPLIT_FILES,
        'n_total': int(len(df)),
        'by_split': by_split,
        'checks': 'IDs valid and unique across all splits; labels 0/1; no missing phase',
        'top_status_vs_label': {k: {str(c): int(v) for c, v in row.items()}
                                for k, row in pd.crosstab(df.status, df.label).iterrows()},
        'note': ('TOP labels are not a function of current status: e.g. completed trials can be 0. '
                 'They are used as supplied. status/why_stop are TOP columns kept only for the audit.'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-repo', required=True, type=Path, help='local clone of the TOP repo')
    args = ap.parse_args()
    commit = subprocess.run(['git', '-C', str(args.top_repo), 'rev-parse', 'HEAD'],
                            capture_output=True, text=True, check=True).stdout.strip()

    df = load(args.top_repo)
    check(df)
    cols = ['nctid', 'label', 'split', 'phase']
    full = df[cols].sort_values('nctid')
    sample = stratified_sample(df)[cols]

    full.to_csv(OUT / 'top_phase2_all.csv', index=False)
    sample.to_csv(OUT / 'top_phase2_sample50.csv', index=False)
    (OUT / 'top_nctids_all.txt').write_text('\n'.join(full.nctid) + '\n')
    (OUT / 'top_nctids_sample50.txt').write_text('\n'.join(sample.nctid) + '\n')
    s = stats(df, commit)
    s['sample50'] = {'n': int(len(sample)), 'seed': SEED,
                     'cells': {f'{k[0]}/label={k[1]}': int(v)
                               for k, v in sample.groupby(['split', 'label']).size().items()}}
    (OUT / 'top_phase2_stats.json').write_text(json.dumps(s, indent=2) + '\n')
    print(json.dumps({k: s[k] for k in ['commit', 'n_total', 'by_split', 'sample50']}, indent=2))


if __name__ == '__main__':
    main()
