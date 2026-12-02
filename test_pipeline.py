"""Offline tests: missing values, phase flags, and join integrity."""
import tempfile
import unittest
from pathlib import Path
import json
import pandas as pd
from fetch_trials import flatten, read_sidecar, read_ids, norm_phase, counts

class PipelineTests(unittest.TestCase):
    def test_missing_and_combined_phase(self):
        row = flatten({'study': {'protocolSection': {'identificationModule': {'nctId': 'NCT00000001'},
            'designModule': {'phases': ['PHASE1', 'PHASE2']},
            'statusModule': {'startDateStruct': {'date': '2012-04', 'type': 'ACTUAL'}}}}})
        self.assertTrue(row['is_phase1_phase2'])
        self.assertFalse(row['is_pure_phase2'])
        self.assertIsNone(row['lbl_has_results'])
        self.assertIsNone(row['registry_site_count'])
        self.assertEqual(row['start_date_precision'], 'month')
        self.assertNotIn('label', row)
        self.assertNotIn('split', row)

    def test_split_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'splits.csv'
            path.write_text('nctid,split\nNCT00000001,train\nNCT00000001,test\n')
            with self.assertRaises(ValueError):
                read_sidecar(path, 'split')

    def test_id_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ids.txt'
            path.write_text('NCT00000001\nnct00000001\n')
            self.assertEqual(read_ids(path), (['NCT00000001'], 1))
            path.write_text('wrong\n')
            with self.assertRaises(ValueError):
                read_ids(path)

    def test_split_alias_and_phase_normalisation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'splits.csv'
            path.write_text('nctid,split\nNCT00000001,valid\nNCT00000002,Test\n')
            self.assertEqual(read_sidecar(path, 'split').split.tolist(), ['validation', 'test'])
        self.assertEqual(norm_phase('phase 1/phase 2'), 'PHASE1/PHASE2')
        self.assertEqual(norm_phase('Phase II/III'), 'PHASE2/PHASE3')
        self.assertEqual(norm_phase(['PHASE2']), 'PHASE2')
        self.assertEqual(norm_phase(['NA']), 'NA')

    def test_dates_and_registration_timing(self):
        row = flatten({'study': {'protocolSection': {'identificationModule': {'nctId': 'NCT00000001'},
            'statusModule': {'startDateStruct': {'date': '2012-04'}, 'studyFirstSubmitDate': '2012-06-03',
                             'studyFirstPostDateStruct': {'date': '2012-06-05', 'type': 'ESTIMATED'}}}}})
        self.assertTrue(row['registered_after_start'])
        self.assertEqual(row['first_posted_date_type'], 'ESTIMATED')
        self.assertEqual(row['first_posted_date_precision'], 'day')
        self.assertEqual(row['first_submitted_date'], '2012-06-03')
        row = flatten({'study': {'protocolSection': {'identificationModule': {'nctId': 'NCT00000001'},
            'statusModule': {'startDateStruct': {'date': '2012-04'}, 'studyFirstSubmitDate': '2012-04-20'}}}})
        self.assertFalse(row['registered_after_start'])  # same month counts as not after


    def test_counts_json_safe_with_missing(self):
        c = counts(pd.Series(['ACTUAL', None, 'ACTUAL'], dtype='string'))
        self.assertEqual(c, {'ACTUAL': 2, 'missing': 1})
        json.dumps(c)  # must not raise


if __name__ == '__main__':
    unittest.main()
