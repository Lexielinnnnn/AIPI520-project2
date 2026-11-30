#!/usr/bin/env python3
"""Sanity check of eligibility features. Uses TRAIN and VALIDATION labels only; the test split is never read.

Not the project's model (that is Part C). Purpose: confirm the features carry signal, spot leaks or
artifacts, and give descriptive numbers for the interpretation slide.

    python part_b/eligibility_signal_check.py --trials outputs/full/trials.parquet
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / 'outputs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', required=True)
    args = ap.parse_args()
    lab = pd.read_parquet(args.trials, columns=['nctid', 'split', 'label', 'condition_mesh_ancestors_json', 'condition_meshes_json'])
    mesh = (lab.condition_meshes_json.fillna('') + lab.condition_mesh_ancestors_json.fillna('')).str.lower()
    lab['oncology'] = mesh.str.contains('neoplasm').astype(int)     # disease-area proxy, for the confounding check only
    lab = lab.drop(columns=['condition_mesh_ancestors_json', 'condition_meshes_json'])
    lab = lab[lab.split.isin(['train', 'validation'])]                     # test excluded on purpose
    df = pd.read_parquet(OUT / 'eligibility_features.parquet').merge(lab, on='nctid', how='inner')
    df['label'] = df.label.astype(int)
    tr, va = df[df.split == 'train'], df[df.split == 'validation']

    simple = [c for c in df.columns if c.startswith('elig_') and not c.startswith('elig_svd_') and c != 'elig_format']
    svd = [c for c in df.columns if c.startswith('elig_svd_')]

    # Univariate train AUROC (direction-free: max(auc, 1-auc)); NaNs dropped per feature.
    uni = []
    for c in simple:
        s = tr[[c, 'label']].dropna()
        if s[c].nunique() < 2:
            continue
        auc = roc_auc_score(s.label, s[c])
        uni.append({'feature': c, 'train_auroc': round(auc, 3), 'n': len(s),
                    'direction': 'higher -> success' if auc >= 0.5 else 'higher -> failure',
                    'mean_success': round(float(s[s.label == 1][c].mean()), 3),
                    'mean_failure': round(float(s[s.label == 0][c].mean()), 3)})
    uni = sorted(uni, key=lambda r: -abs(r['train_auroc'] - 0.5))

    def lr(cols, by_oncology=False):
        m = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=2000))
        m.fit(tr[cols], tr.label)
        p = m.predict_proba(va[cols])[:, 1]
        out = {'val_auroc': round(roc_auc_score(va.label, p), 3), 'val_pr_auc': round(average_precision_score(va.label, p), 3)}
        if by_oncology:
            for g, name in [(1, 'within_oncology'), (0, 'within_non_oncology')]:
                k = (va.oncology == g).to_numpy()
                out[name] = {'n': int(k.sum()), 'val_auroc': round(roc_auc_score(va.label[k], p[k]), 3)}
        return out

    res = {
        'note': 'Train fit, validation score. Test split not used. Eligibility features ONLY, no other trial info.',
        'n_train': len(tr), 'n_validation': len(va),
        'validation_base_rate': round(float(va.label.mean()), 3),
        'logreg_val': {'simple_features': lr(simple), 'svd_only': lr(svd), 'simple_plus_svd': lr(simple + svd, by_oncology=True),
                     'oncology_flag_only': lr(['oncology'])},
        'oncology_check': {'train_oncology_share': round(float(tr.oncology.mean()), 3),
                           'train_success_rate_oncology': round(float(tr[tr.oncology == 1].label.mean()), 3),
                           'train_success_rate_non_oncology': round(float(tr[tr.oncology == 0].label.mean()), 3)},
        'pdq_check': {'train_pdq_share': round(float(tr.elig_is_pdq.mean()), 3),
                      'train_success_rate_pdq': round(float(tr[tr.elig_is_pdq == 1].label.mean()), 3),
                      'train_success_rate_non_pdq': round(float(tr[tr.elig_is_pdq == 0].label.mean()), 3),
                      'test_pdq_share': 'see eligibility_qc.json format_by_split (computed there, no labels needed)'},
        'univariate_train': uni,
    }
    (OUT / 'eligibility_signal_check.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'univariate_train'}, indent=2))
    print('top univariate:', *[f"{u['feature']} {u['train_auroc']} ({u['direction']})" for u in uni[:10]], sep='\n  ')


if __name__ == '__main__':
    main()
