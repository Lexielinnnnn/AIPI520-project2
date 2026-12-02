#!/usr/bin/env python3
"""ClinicalTrials.gov Part A. Current records, not historical snapshots."""
import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = 'https://clinicaltrials.gov/api/v2/studies/'


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def read_ids(path):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if 'nctid' not in (reader.fieldnames or []):
                raise ValueError('CSV must contain a nctid column')
            values = [r['nctid'] for r in reader]
    else:
        values = [x.split('#')[0].strip() for x in path.read_text(encoding='utf-8-sig').splitlines()]
        values = [v for v in values if v]
    ids = [v.strip().upper() for v in values]
    invalid = [v for v in ids if not re.fullmatch(r'NCT\d{8}', v)]
    if invalid:
        raise ValueError(f'Invalid NCT IDs: {invalid[:10]}')
    if not ids:
        raise ValueError('No IDs supplied')
    return list(dict.fromkeys(ids)), len(ids) - len(set(ids))


def fetch(args):
    ids, duplicates = read_ids(args.ids)
    root = Path(args.data_dir)
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=['GET'], respect_retry_after_header=True)))
    failed, success = [], []
    for i, nctid in enumerate(ids, 1):
        path = raw / f'{nctid}.json'
        try:
            if path.exists() and not args.refresh:
                item = json.loads(path.read_text())
            else:
                response = session.get(API + nctid, timeout=(10, 60))
                response.raise_for_status()
                time.sleep(args.sleep)  # be polite: ~6k sequential requests for TOP Phase II
                item = {'retrieved_at': datetime.now(timezone.utc).isoformat(),
                        'source_url': API + nctid, 'study': response.json()}
            actual = item['study']['protocolSection']['identificationModule']['nctId']
            if actual != nctid:
                raise ValueError(f'Returned ID {actual} differs from {nctid}')
            write_json(path, item)
            success.append(nctid)
            print(f'[{i}/{len(ids)}] {nctid} OK', flush=True)
        except (requests.RequestException, ValueError, KeyError) as exc:
            failed.append({'nctid': nctid, 'error': str(exc)})
            print(f'[{i}/{len(ids)}] {nctid} FAILED: {exc}', file=sys.stderr)
    write_json(root / 'fetch_report.json', {'requested_ids': ids, 'duplicate_input_ids': duplicates,
               'successful_ids': success, 'failed': failed})
    pd.DataFrame(failed, columns=['nctid', 'error']).to_csv(root / 'failed_ids.csv', index=False)
    return 1 if failed else 0


def precision(date):
    return {4: 'year', 7: 'month', 10: 'day'}.get(len(date or ''), 'unknown')


def norm_phase(value):
    """'phase 1/phase 2', 'Phase II', ['PHASE1','PHASE2'] -> 'PHASE1/PHASE2'; nothing -> 'NA'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 'NA'
    text = ' '.join(value) if isinstance(value, (list, tuple)) else str(value)
    text = re.sub(r'\bIII\b', '3', re.sub(r'\bII\b', '2', re.sub(r'\bI\b', '1', text, flags=re.I), flags=re.I), flags=re.I)
    nums = sorted(set(re.findall(r'[1-4]', text)))
    return '/'.join(f'PHASE{n}' for n in nums) if nums else 'NA'


def flatten(item):
    study = item['study']
    p = study['protocolSection']
    ident = p.get('identificationModule', {})
    status = p.get('statusModule', {})
    design = p.get('designModule', {})
    info = design.get('designInfo', {})
    eligibility = p.get('eligibilityModule', {})
    sponsor = p.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {})
    arms = p.get('armsInterventionsModule', {})
    locations = p.get('contactsLocationsModule', {}).get('locations')
    outcomes = p.get('outcomesModule', {}).get('primaryOutcomes')
    phases = design.get('phases', [])
    enroll = design.get('enrollmentInfo', {})
    derived = study.get('derivedSection', {})
    collaborators = p.get('sponsorCollaboratorsModule', {}).get('collaborators')
    # Nested fields use JSON strings for stable cross-file and Parquet types.
    j = lambda v: json.dumps(v, ensure_ascii=False) if v is not None else None
    row = {
        'nctid': ident['nctId'], 'brief_title': ident.get('briefTitle'),
        'retrieved_at': item.get('retrieved_at'), 'source_url': item.get('source_url'),
        'record_snapshot': 'current_registry', 'study_type': design.get('studyType'),
        'phases_json': j(phases), 'is_pure_phase2': phases == ['PHASE2'],
        'is_phase1_phase2': 'PHASE1' in phases and 'PHASE2' in phases,
        'is_phase2_phase3': 'PHASE2' in phases and 'PHASE3' in phases,
        'registry_has_phase2': 'PHASE2' in phases,
        'conditions_json': j(p.get('conditionsModule', {}).get('conditions')),
        'phase_registry_norm': norm_phase(phases),
        'keywords_json': j(p.get('conditionsModule', {}).get('keywords')),
        'condition_meshes_json': j(derived.get('conditionBrowseModule', {}).get('meshes')),
        'condition_mesh_ancestors_json': j(derived.get('conditionBrowseModule', {}).get('ancestors')),
        'intervention_meshes_json': j(derived.get('interventionBrowseModule', {}).get('meshes')),
        'intervention_mesh_ancestors_json': j(derived.get('interventionBrowseModule', {}).get('ancestors')),
        'collaborators_json': j(collaborators),
        'sponsor': sponsor.get('name'), 'sponsor_class': sponsor.get('class'),
        'interventions_json': j(arms.get('interventions')), 'arms_json': j(arms.get('armGroups')),
        'allocation': info.get('allocation'), 'intervention_model': info.get('interventionModel'),
        'masking': info.get('maskingInfo', {}).get('masking'),
        'who_masked_json': j(info.get('maskingInfo', {}).get('whoMasked')), 'primary_purpose': info.get('primaryPurpose'),
        'eligibility_text': eligibility.get('eligibilityCriteria'), 'minimum_age': eligibility.get('minimumAge'),
        'maximum_age': eligibility.get('maximumAge'), 'sex': eligibility.get('sex'),
        'healthy_volunteers': eligibility.get('healthyVolunteers'),
        'brief_summary': p.get('descriptionModule', {}).get('briefSummary'),
        'primary_outcomes_json': j(outcomes), 'primary_outcome_count': len(outcomes) if outcomes is not None else None,
        'registry_enrollment': enroll.get('count'), 'registry_enrollment_type': enroll.get('type'),
        'registry_site_count': len(locations) if locations is not None else None,
        'registry_countries_json': j(sorted({x['country'] for x in locations if x.get('country')})) if locations is not None else None,
        'lbl_overall_status': status.get('overallStatus'), 'lbl_why_stopped': status.get('whyStopped'),
        'lbl_has_results': study.get('hasResults'), 'lbl_results_json': j(study.get('resultsSection')),
        'lbl_references_json': j(p.get('referencesModule')),
        'registry_version_holder': derived.get('miscInfoModule', {}).get('versionHolder'),
    }
    for key, out in [('startDateStruct', 'start'), ('primaryCompletionDateStruct', 'lbl_primary_completion'),
                     ('completionDateStruct', 'lbl_completion')]:
        value = status.get(key, {})
        date = value.get('date')
        row[out + '_date'] = date
        row[out + '_date_type'] = value.get('type')
        row[out + '_date_precision'] = precision(date)
    # Registry posting dates (timing checks, history extension). Not model inputs.
    for key, out in [('studyFirstPostDateStruct', 'first_posted'), ('lastUpdatePostDateStruct', 'last_update_posted'),
                     ('resultsFirstPostDateStruct', 'lbl_results_first_posted')]:
        value = status.get(key) or {}
        row[out + '_date'] = value.get('date')
        row[out + '_date_type'] = value.get('type')
        row[out + '_date_precision'] = precision(value.get('date'))
    submitted = status.get('studyFirstSubmitDate')  # plain string in API v2, no type
    row['first_submitted_date'] = submitted
    row['first_submitted_date_precision'] = precision(submitted)
    start = row['start_date']
    # Compare at the start date's precision, e.g. start '2012-05' vs submitted '2012-06-03'.
    row['registered_after_start'] = (submitted[:len(start)] > start) if (start and submitted) else None
    return row


def counts(series):
    """value_counts as a JSON-safe dict; missing values are counted under 'missing'."""
    return {('missing' if pd.isna(k) else str(k)): int(v) for k, v in series.value_counts(dropna=False).items()}


def read_sidecar(path, column):
    df = pd.read_csv(path, dtype=str)
    if not {'nctid', column}.issubset(df.columns):
        raise ValueError(f'{path} must contain nctid and {column}')
    df['nctid'] = df.nctid.str.strip().str.upper()
    if df.nctid.isna().any() or not df.nctid.str.fullmatch(r'NCT\d{8}').all():
        raise ValueError(f'Invalid IDs in {path}')
    if df.nctid.duplicated().any():
        raise ValueError(f'Duplicate IDs in {path}; resolve duplicates / split overlaps first')
    if column == 'split':
        # TOP's own files say 'valid'; normalise the obvious aliases, reject anything else.
        df[column] = df[column].str.strip().str.lower().replace({'valid': 'validation', 'val': 'validation'})
    allowed = {'0', '1'} if column == 'label' else {'train', 'validation', 'test'} if column == 'split' else None
    if allowed and not df[column].isin(allowed).all():
        raise ValueError(f'{column} must use {sorted(allowed)}; map aliases explicitly')
    if df[column].isna().any():
        raise ValueError(f'Missing {column} values in {path}')
    return df[['nctid', column]]


def parse(args):
    root = Path(args.data_dir)
    ids, duplicates = read_ids(args.ids)
    rows, missing = [], []
    for nctid in ids:
        path = root / 'raw' / f'{nctid}.json'
        if not path.exists():
            missing.append(nctid)
            continue
        row = flatten(json.loads(path.read_text()))
        if row['nctid'] != nctid:
            raise ValueError(f'ID mismatch in {path}')
        rows.append(row)
    if not rows:
        raise ValueError('No raw records found. Run fetch first.')
    df = pd.DataFrame(rows)
    top_phase = None
    if args.top_phases:
        top_phase = read_sidecar(args.top_phases, 'phase').rename(columns={'phase': 'top_phase'})
        df = df.merge(top_phase, on='nctid', how='left', validate='one_to_one')
        df['top_phase_norm'] = df['top_phase'].map(lambda v: norm_phase(v) if pd.notna(v) else None)
        # Flag for review only; TOP benchmark membership stays authoritative.
        df['phase_differs_from_top'] = [None if t is None else (t != r)
                                        for t, r in zip(df['top_phase_norm'], df['phase_registry_norm'])]
    # Explicit nullable types avoid all-missing columns changing schema across batches.
    bools = ['is_pure_phase2', 'is_phase1_phase2', 'is_phase2_phase3', 'registry_has_phase2', 'healthy_volunteers',
             'lbl_has_results', 'registered_after_start', 'phase_differs_from_top']
    ints = ['primary_outcome_count', 'registry_enrollment', 'registry_site_count']
    for col in df:
        df[col] = df[col].astype('boolean' if col in bools else 'Int64' if col in ints else 'string')
    report = {'requested': len(ids), 'fetched': len(df), 'duplicate_input_ids': duplicates,
              'missing_raw_ids': missing, 'missing_by_column': df.isna().sum().to_dict(),
              'registry_without_phase2': df.loc[~df.registry_has_phase2, 'nctid'].tolist(),
              'phase_counts': counts(df.phases_json),
              'start_date_missing': df.loc[df.start_date.isna(), 'nctid'].tolist(),
              'start_date_precision_counts': counts(df.start_date_precision),
              'registered_after_start': df.loc[df.registered_after_start.fillna(False), 'nctid'].tolist(),
              'enrollment_type_counts': counts(df.registry_enrollment_type),
              'warning': 'Current registry records; launch-time availability is NOT verified.'}
    if top_phase is not None:
        report['phase_differs_from_top'] = df.loc[df.phase_differs_from_top.fillna(False),
                                                  ['nctid', 'top_phase', 'phases_json']].to_dict('records')
        report['top_phase_missing_for_fetched_ids'] = df.loc[df.top_phase.isna(), 'nctid'].tolist()
    for path, col in [(args.labels, 'label'), (args.splits, 'split')]:
        if path:
            side = read_sidecar(path, col)
            report[col + '_missing_for_fetched_ids'] = sorted(set(df.nctid) - set(side.nctid))
            report[col + '_ids_not_fetched'] = sorted(set(side.nctid) - set(df.nctid))
            df = df.merge(side, on='nctid', how='left', validate='one_to_one')
            if col == 'split':
                report['splits'] = {s: {'requested': int(side.nctid.isin(ids)[side.split == s].sum()),
                    'fetched': int((df.split == s).sum()),
                    'labeled': int(((df.split == s) & df.label.notna()).sum()) if 'label' in df else None}
                    for s in ['train', 'validation', 'test']}
    root.mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / 'trials.parquet', index=False)
    pd.DataFrame({'column': df.columns, 'dtype': [str(x) for x in df.dtypes],
                  'non_null': df.notna().sum().values}).to_csv(root / 'columns.csv', index=False)
    write_json(root / 'quality_report.json', report)
    print(f'Wrote {len(df)} rows to {root / "trials.parquet"}; missing raw records: {len(missing)}')
    return 1 if missing else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['fetch', 'parse']:
        p = commands.add_parser(name)
        p.add_argument('--ids', required=True, help='TXT (one ID per line) or CSV with nctid column')
        p.add_argument('--data-dir', default='data')
        if name == 'fetch':
            p.add_argument('--refresh', action='store_true', help='Replace cached records with current API data')
            p.add_argument('--sleep', type=float, default=0.2, help='Seconds between API requests (default 0.2)')
        else:
            p.add_argument('--labels', help='Optional Yang CSV: nctid,label (0/1)')
            p.add_argument('--splits', help='Optional Yang CSV: nctid,split (train/validation/test; valid is accepted)')
            p.add_argument('--top-phases', help="Optional Yang CSV: nctid,phase (TOP's phase) to flag mismatches")
    args = parser.parse_args()
    try:
        return fetch(args) if args.command == 'fetch' else parse(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    sys.exit(main())
