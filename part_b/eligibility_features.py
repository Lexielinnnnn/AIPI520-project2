#!/usr/bin/env python3
"""Part B: eligibility-criteria text features for Part C.

Input : Part A's trials.parquet (needs nctid, split, eligibility_text).
Output: part_b/outputs/eligibility_features.parquet  (one row per nctid)
        part_b/outputs/eligibility_feature_dictionary.csv
        part_b/outputs/eligibility_tfidf_svd.joblib     (fitted on TRAIN only)
        part_b/outputs/eligibility_qc.json

Leakage rules:
- Features use only the eligibility text. No label, status, date or result field is read.
- TF-IDF vocabulary and SVD are fitted on split == 'train' only, then applied to all rows.
- The text is the CURRENT registry version, not necessarily the launch version (retrospective).

Usage:
    python part_b/eligibility_features.py --trials outputs/full/trials.parquet
Scoring one new trial (for the demo):
    import sys; sys.path.insert(0, 'part_b')          # the .joblib needs this module importable
    from eligibility_features import featurize_one
    featurize_one(text, model_path='part_b/outputs/eligibility_tfidf_svd.joblib')
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'outputs'
N_SVD = 64
SEED = 520

# ---------------------------------------------------------------- parsing
_ESCAPE = re.compile(r'\\([<>=^*_\[\]()#~|-])')            # registry markdown escapes: \> \< \^ ...
_BULLET = re.compile(r'^(?P<indent>\s*)(?:[*\-•+]|\d{1,3}[.)]|[a-zA-Z][.)])\s+\S')
# Header core: up to 3 qualifier words ("Key", "Main", "Primary"...), then inclusion/exclusion,
# optional "criteria", optional short tail ("for healthy volunteers"). No sentence punctuation.
_HDR = re.compile(r'^(?P<pre>(?:\w+\s+){0,3}?)(?P<kind>inclusion|exclusion)s?(?P<crit>\s+criteria)?(?P<tail>[^.;]{0,40})$', re.I)
_PDQ = re.compile(r'^(disease characteristics|patient characteristics|prior concurrent therapy)$', re.I)
_INLINE = re.compile(r'^\s*(?:[*\-•]\s+)?(?P<head>(?:\w+\s+){0,3}?(?:inclusion|exclusion)s?\s+criteria'
                     r'|disease characteristics|patient characteristics|prior concurrent therapy)\s*:\s*(?P<body>\S.*)$', re.I)
_MARKER = re.compile(r'^\s*(?:[*\-•+]|\d{1,3}[.)])\s+')


def clean(text):
    if not isinstance(text, str):
        return ''
    return _ESCAPE.sub(r'\1', text.replace('\r\n', '\n')).strip()


def _split_inline_headers(lines):
    """'DISEASE CHARACTERISTICS: Histologically confirmed ...' -> header line + content line."""
    out = []
    for line in lines:
        m = _INLINE.match(line)
        if m and _header_kind(m.group('head') + ':'):
            out += [m.group('head') + ':', m.group('body')]
        else:
            out.append(line)
    return out


def _header_kind(line):
    """'incl' / 'excl' / 'pdq' if the line is a section header, else None.

    A header may carry a list marker ('* Exclusion Criteria:'), but then it must end with ':' or
    contain 'criteria', so list items such as '* Exclusion of patients with X' are not headers.
    """
    raw = line.strip()
    if re.match(r'^-+\w', raw):                       # '-INCLUSION CRITERIA:' (dash, no space)
        raw = raw.lstrip('-')
    bulleted = bool(_MARKER.match(raw))
    s = _MARKER.sub('', raw).strip('*#_ ')
    has_colon = s.endswith(':')
    s = s.rstrip(':').replace('_', ' ').strip()
    if not s or len(s) > 80:
        return None
    if _PDQ.match(s):
        return 'pdq'
    m = _HDR.match(s)
    if not m:
        return None
    if re.search(r'inclusion', m.group('pre'), re.I) or re.search(r'\bexclusion', m.group('tail'), re.I):
        return None                                   # 'Inclusion/Exclusion criteria' etc.: ambiguous
    explicit = has_colon or m.group('crit')
    if bulleted and not explicit:
        return None
    if not explicit and m.group('tail').strip():      # 'Exclusion of patients ...' without colon
        return None
    return 'incl' if m.group('kind').lower() == 'inclusion' else 'excl'


def _count_items(lines):
    """Criteria = bullet/numbered lines. If a section has no bullets, each non-empty line counts."""
    bullets = [m for m in (_BULLET.match(l) for l in lines) if m]
    if bullets:
        depths = [len(m.group('indent').expandtabs(4)) for m in bullets]
        base = min(depths)
        return len(bullets), sum(d > base for d in depths), True
    return sum(bool(l.strip()) for l in lines), 0, False


def parse(text):
    """Split criteria into inclusion / exclusion sections and count items."""
    lines = _split_inline_headers(clean(text).split('\n'))
    sections = {'incl': [], 'excl': [], 'other': []}
    current, kinds, incl_inferred = 'other', set(), False
    for line in lines:
        kind = _header_kind(line)
        if kind:
            if kind == 'excl' and not kinds & {'incl', 'excl'} and any(l.strip() for l in sections['other']):
                # Exclusion header but no inclusion header: by registry convention the criteria
                # listed before it ('Eligibility Criteria:', untitled list) are the inclusion criteria.
                sections['incl'], sections['other'] = sections['other'], []
                kinds.add('incl')
                incl_inferred = True
            kinds.add(kind)
            if kind in ('incl', 'excl'):
                current = kind
            # PDQ sub-headers inside an inclusion/exclusion section do not end that section.
            continue
        sections[current].append(line)
    if 'incl' in kinds and 'excl' in kinds:
        fmt = 'incl_excl'
    elif 'incl' in kinds or 'excl' in kinds:
        fmt = 'incl_or_excl_only'
    elif 'pdq' in kinds:
        fmt = 'pdq'
    else:
        fmt = 'unstructured'
    # Same counting rule per section; totals are sums, so n_items == n_incl + n_excl + n_other.
    counts = {k: _count_items(v) for k, v in sections.items()}
    n_incl, n_excl = counts['incl'][0], counts['excl'][0]
    n_all = sum(c[0] for c in counts.values())
    n_nested = sum(c[1] for c in counts.values())
    has_bullets = any(c[2] for c in counts.values())
    return {
        'format': fmt, 'incl_inferred': incl_inferred,
        'n_items': n_all, 'n_nested': n_nested, 'has_bullets': has_bullets,
        'n_incl': n_incl, 'n_excl': n_excl,
        'incl_text': '\n'.join(sections['incl']).strip(), 'excl_text': '\n'.join(sections['excl']).strip(),
    }


# ---------------------------------------------------------------- keyword flags
# Mentioned anywhere in the criteria (inclusion OR exclusion): "the criteria address X".
FLAGS = {
    'performance_status': r'\becog\b|karnofsky|\bkps\b|zubrod|lansky|performance status',
    'organ_function_labs': r'creatinine|bilirubin|\bast\b|\balt\b|sgot|sgpt|transaminase|neutrophil|\banc\b|platelet'
                           r'|ha?emoglobin|\buln\b|upper limit of normal|\begfr\b|glomerular',
    'pregnancy_contraception': r'pregnan|breast[- ]?feed|lactat|nursing|contracepti',
    'prior_treatment_failure': r'refractory|relapsed|recurren|previously treated|failed|failure of|progress\w* (?:on|after|following|despite)'
                               r'|resistan|intoleran',
    'treatment_naive': r'na[iï]ve|untreated|no prior (?:\w+ ){0,2}(?:therapy|treatment|chemotherapy)|newly diagnosed',
    'measurable_disease': r'measurable|recist',
    'brain_metastases': r'(?:brain|cns|central nervous system)\W+(?:\w+\W+){0,3}?metasta|leptomeningeal',
    'biomarker': r'mutation|mutant|amplifi|overexpress|\bher-?2\b|\begfr\b|\balk\b|\bkras\b|\bbraf\b|pd-?l1|\bbrca|biomarker'
                 r'|genotyp|fusion|rearrangement',
    'histologic_confirmation': r'histolog\w*|cytolog\w*|patholog\w* (?:\w+ )?(?:confirmed|proven|documented)',
    'infection_hiv_hepatitis': r'\bhiv\b|human immunodeficiency|hepatitis|\bhbv\b|\bhcv\b',
    'cardiac': r'\bqtc?\b|ejection fraction|lvef|myocardial infarction|heart failure|nyha|arrhythmi|angina',
    'life_expectancy': r'life expectancy',
    'concomitant_meds': r'concomitant|concurrent (?:\w+ )?(?:medication|therap|treatment|use)',
    'investigational_washout': r'investigational|washout|wash-out',
    'informed_consent': r'consent',
    'psychiatric_substance': r'psychiatric|depress|alcohol|substance|drug abuse',
    'bmi_weight': r'\bbmi\b|body mass index|body weight',
}
_FLAGS = {k: re.compile(v, re.I) for k, v in FLAGS.items()}
_THRESH = re.compile(r'[≥≤<>]|at least|greater than|less than|more than|no more than|or more|or less|minimum of|maximum of|up to', re.I)
_WINDOW = re.compile(r'within (?:the )?(?:past |last |previous )?\d+\s*(?:days?|weeks?|months?|years?|hours?)'
                     r'|\d+\s*(?:days?|weeks?|months?|years?)\s+(?:prior|before|preceding)', re.I)


def simple_features(text):
    t = clean(text)
    p = parse(text)
    words = re.findall(r'\w+', t)
    structured = p['format'] == 'incl_excl'
    row = {
        'elig_format': p['format'],
        'elig_is_incl_excl': int(structured),
        'elig_incl_inferred': int(p['incl_inferred']),
        'elig_is_pdq': int(p['format'] == 'pdq'),
        'elig_has_bullets': int(p['has_bullets']),
        'elig_n_chars': len(t),
        'elig_n_words': len(words),
        'elig_n_items': p['n_items'],
        'elig_n_nested_items': p['n_nested'],
        # Inclusion/exclusion split is only defined when both headers exist; otherwise NaN, not 0.
        'elig_n_incl': p['n_incl'] if structured else np.nan,
        'elig_n_excl': p['n_excl'] if structured else np.nan,
        'elig_incl_words': len(re.findall(r'\w+', p['incl_text'])) if structured else np.nan,
        'elig_excl_words': len(re.findall(r'\w+', p['excl_text'])) if structured else np.nan,
        'elig_n_thresholds': len(_THRESH.findall(t)),
        'elig_n_time_windows': len(_WINDOW.findall(t)),
    }
    row['elig_excl_incl_ratio'] = (row['elig_n_excl'] / row['elig_n_incl']
                                   if structured and p['n_incl'] > 0 else np.nan)
    for k, rx in _FLAGS.items():
        row[f'elig_kw_{k}'] = int(bool(rx.search(t)))
    row['elig_n_kw_flags'] = sum(row[f'elig_kw_{k}'] for k in FLAGS)
    return row


# ---------------------------------------------------------------- TF-IDF + SVD (train only)
def _tfidf_text(text):
    return re.sub(r'\d+(?:[.,]\d+)*', ' NUM ', clean(text).lower())


def fit_svd(train_texts):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(
        TfidfVectorizer(preprocessor=_tfidf_text, ngram_range=(1, 2), min_df=5, max_df=0.9,
                        max_features=30000, sublinear_tf=True, stop_words='english'),
        TruncatedSVD(n_components=N_SVD, random_state=SEED))
    pipe.fit(train_texts)
    return pipe


def svd_frame(pipe, texts, index):
    return pd.DataFrame(pipe.transform(texts), index=index,
                        columns=[f'elig_svd_{i:02d}' for i in range(N_SVD)])


def featurize_one(text, model_path=OUT / 'eligibility_tfidf_svd.joblib'):
    """All features for one trial's criteria text, same columns as the parquet (minus nctid)."""
    import joblib
    row = pd.DataFrame([simple_features(text)])
    return pd.concat([row, svd_frame(joblib.load(model_path), [text], row.index)], axis=1)


# ---------------------------------------------------------------- main
def describe():
    d = {
        'elig_format': 'Text layout: incl_excl (both headers), incl_or_excl_only, pdq (NCI PDQ: disease/patient characteristics), unstructured',
        'elig_is_incl_excl': '1 if both inclusion and exclusion headers were found',
        'elig_incl_inferred': '1 if there was no inclusion header and the text before the exclusion header was taken as inclusion',
        'elig_is_pdq': '1 if NCI PDQ layout (older NCI trials; no incl/excl split)',
        'elig_has_bullets': '1 if any bullet/numbered list lines exist (else items = non-empty lines)',
        'elig_n_chars': 'Characters in cleaned text',
        'elig_n_words': 'Word tokens in cleaned text',
        'elig_n_items': 'Number of criteria (bullet/numbered lines at any depth; header lines excluded)',
        'elig_n_nested_items': 'Criteria indented below the top level (sub-criteria)',
        'elig_n_incl': 'Inclusion criteria count; NaN unless elig_is_incl_excl',
        'elig_n_excl': 'Exclusion criteria count; NaN unless elig_is_incl_excl',
        'elig_incl_words': 'Words in inclusion section; NaN unless elig_is_incl_excl',
        'elig_excl_words': 'Words in exclusion section; NaN unless elig_is_incl_excl',
        'elig_excl_incl_ratio': 'n_excl / n_incl; NaN unless elig_is_incl_excl and n_incl > 0',
        'elig_n_thresholds': 'Numeric comparators (>=, <, at least, up to, ...): proxy for quantitative strictness',
        'elig_n_time_windows': 'Time windows such as "within 30 days" / "4 weeks prior"',
        'elig_n_kw_flags': 'How many of the keyword flags below are 1',
    }
    for k, v in FLAGS.items():
        d[f'elig_kw_{k}'] = f'1 if the criteria mention it anywhere (incl. or excl.); regex: {v}'
    for i in range(N_SVD):
        d[f'elig_svd_{i:02d}'] = 'TF-IDF (1-2 grams, numbers->NUM) + TruncatedSVD component; fitted on train split only'
    return pd.DataFrame({'feature': list(d), 'description': list(d.values())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', required=True, help="Part A trials.parquet")
    args = ap.parse_args()
    import joblib

    trials = pd.read_parquet(args.trials, columns=['nctid', 'split', 'eligibility_text'])
    if trials.nctid.duplicated().any():
        raise SystemExit('duplicate nctid in trials.parquet')
    if not trials.split.isin(['train', 'validation', 'test']).all():
        raise SystemExit('split must be train/validation/test for every row')
    trials = trials.set_index('nctid')

    simple = pd.DataFrame([simple_features(t) for t in trials.eligibility_text], index=trials.index)
    is_train = trials.split.eq('train')
    pipe = fit_svd(trials.eligibility_text[is_train].fillna(''))
    svd = svd_frame(pipe, trials.eligibility_text.fillna(''), trials.index)
    feats = pd.concat([simple, svd], axis=1).reset_index()

    OUT.mkdir(exist_ok=True)
    feats.to_parquet(OUT / 'eligibility_features.parquet', index=False)
    describe().to_csv(OUT / 'eligibility_feature_dictionary.csv', index=False)
    joblib.dump(pipe, OUT / 'eligibility_tfidf_svd.joblib')

    svd_step = pipe.steps[-1][1]
    qc = {
        'input': args.trials, 'n_trials': int(len(feats)),
        'sklearn_version': __import__('sklearn').__version__,   # the .joblib needs the same version to load
        'n_features': int(feats.shape[1] - 1),
        'svd': {'fit_rows': int(is_train.sum()), 'fit_split': 'train',
                'vocab_size': int(len(pipe.steps[0][1].vocabulary_)),
                'explained_variance_total': round(float(svd_step.explained_variance_ratio_.sum()), 4)},
        'empty_text': int(trials.eligibility_text.fillna('').str.strip().eq('').sum()),
        'format_by_split': pd.crosstab(simple.elig_format, trials.split).to_dict(),
        'items_lt_incl_plus_excl (must be 0)': int((simple.elig_n_items < simple.elig_n_incl + simple.elig_n_excl).sum()),
        'incl_inferred': int(simple.elig_incl_inferred.sum()),
        'incl_excl_with_zero_incl_or_excl': int(((simple.elig_is_incl_excl == 1) &
                                                 ((simple.elig_n_incl == 0) | (simple.elig_n_excl == 0))).sum()),
        'numeric_summary': simple.select_dtypes('number').describe().round(2).to_dict(),
    }
    (OUT / 'eligibility_qc.json').write_text(json.dumps(qc, indent=2, default=str) + '\n')
    print(json.dumps({k: qc[k] for k in ['n_trials', 'n_features', 'svd', 'empty_text', 'format_by_split',
                                         'incl_excl_with_zero_incl_or_excl', 'items_lt_incl_plus_excl (must be 0)', 'incl_inferred']}, indent=2))


if __name__ == '__main__':
    # Run through the importable module so the pickled TF-IDF preprocessor is
    # 'eligibility_features._tfidf_text', not '__main__._tfidf_text' (loadable from any script).
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import eligibility_features
    eligibility_features.main()
