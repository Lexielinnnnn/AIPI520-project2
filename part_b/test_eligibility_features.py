"""Unit tests for the eligibility parser. Run: python -m pytest part_b/test_eligibility_features.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eligibility_features import _header_kind, parse, simple_features  # noqa: E402


def test_standard_layout_with_nested_and_escapes():
    t = 'Inclusion Criteria:\n\n* Age \\>= 18\n* ECOG 0-1\n\n  * sub item\n\nExclusion Criteria:\n\n* Pregnant\n* Brain metastases\n* HIV'
    f = simple_features(t)
    assert f['elig_format'] == 'incl_excl'
    assert (f['elig_n_items'], f['elig_n_nested_items'], f['elig_n_incl'], f['elig_n_excl']) == (6, 1, 3, 3)
    assert f['elig_n_thresholds'] == 1            # '\>=' unescaped to '>='
    assert f['elig_kw_brain_metastases'] == f['elig_kw_infection_hiv_hepatitis'] == f['elig_kw_performance_status'] == 1


def test_key_headers_and_numbered_items():
    p = parse('Key Inclusion Criteria:\n\n1. Adults\n2. HER2 positive\n\nKey Exclusion Criteria:\n\n1. Prior trastuzumab')
    assert (p['format'], p['n_incl'], p['n_excl']) == ('incl_excl', 2, 1)


def test_bulleted_and_uppercase_headers():
    p = parse('* INCLUSION CRITERIA:\n\nGood health.\nBMI > 30\n\nEXCLUSION CRITERIA:\n\nDiabetes')
    assert (p['format'], p['n_incl'], p['n_excl']) == ('incl_excl', 2, 1)


def test_dash_header_and_inferred_inclusion():
    assert _header_kind('-INCLUSION CRITERIA:') == 'incl'
    p = parse('Eligibility Criteria:\n\n* NSCLC\n* ECOG 0-1\n\nExclusion Criteria:\n\n* Pregnant')
    assert (p['format'], p['incl_inferred'], p['n_incl'], p['n_excl']) == ('incl_excl', True, 2, 1)
    assert parse('Inclusion Criteria:\n\n* a\n\nExclusion Criteria:\n\n* b')['incl_inferred'] is False


def test_escaped_underscore_header():
    assert _header_kind('Exclusion\\_Criteria:'.replace('\\', '')) == 'excl'


def test_list_items_are_not_headers():
    for line in ['* Exclusion of patients with renal failure', '* Patients excluded from other trials',
                 'NOTE: Other protocol defined Inclusion/ Exclusion criteria may apply.',
                 'Inclusion/Exclusion criteria']:
        assert _header_kind(line) is None, line


def test_pdq_layout_including_inline_headers():
    # Inline headers are split off; with no bullets, each non-empty content line is one item.
    p = parse('DISEASE CHARACTERISTICS: Confirmed gastric cancer\n\nPATIENT CHARACTERISTICS: Age 18+\n\nPRIOR CONCURRENT THERAPY: No prior chemo')
    assert p['format'] == 'pdq' and p['n_items'] == 3
    # Rule: if any bullets exist, only bullets count (lead-in sentences are not criteria).
    assert parse('Inclusion Criteria:\n\nPatients must:\n\n* be adults\n\nExclusion Criteria:\n\n* pregnant')['n_incl'] == 1
    f = simple_features('DISEASE CHARACTERISTICS:\n\n* Measurable disease')
    assert math.isnan(f['elig_n_incl']) and math.isnan(f['elig_excl_incl_ratio'])


def test_pdq_subheaders_inside_inclusion_section():
    p = parse('Inclusion criteria:\n\nDISEASE CHARACTERISTICS:\n\n* Breast cancer\n\nPATIENT CHARACTERISTICS:\n\n* Female\n\nExclusion criteria:\n\n* Pregnant')
    assert (p['format'], p['n_incl'], p['n_excl']) == ('incl_excl', 2, 1)


def test_partial_unstructured_and_empty():
    assert parse('Inclusion Criteria:\n* healthy adults\n* BMI 18-30')['format'] == 'incl_or_excl_only'
    p = parse('Patients with type 2 diabetes\nAge 18-65 years')
    assert (p['format'], p['n_items'], p['has_bullets']) == ('unstructured', 2, False)
    f = simple_features(None)
    assert f['elig_n_chars'] == 0 and f['elig_n_items'] == 0 and math.isnan(f['elig_n_excl'])
