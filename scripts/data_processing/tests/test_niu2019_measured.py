import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.data_processing.niu2019_measured import validate_events, range_table, CAPTURE


class MeasuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[3]
        default_events=root/'scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/niu2019/measured-events-v3.json'
        cls.report=json.loads(Path(os.environ.get('NIU_EVENT_MANIFEST',default_events)).read_text())

    def test_all_frozen_events_and_exact_support(self):
        events,windows=validate_events(self.report)
        self.assertEqual(len(events),36)
        self.assertEqual(len({e['group_id'] for e in events}),6)
        self.assertTrue(all(b-a==10500 for a,b in windows))
        self.assertEqual(CAPTURE['native_bin_spacing_hz'],'1/7')
        self.assertFalse(CAPTURE['temporal_averaging'])
        self.assertFalse(CAPTURE['source_envelope_calibrated'])

    def test_reject_missing_or_reordered_low_strength_events(self):
        for modification in ('drop','order','overlap','label_selection'):
            r=copy.deepcopy(self.report)
            if modification=='drop':r['events'].pop(0)
            elif modification=='order':r['events'][0],r['events'][1]=r['events'][1],r['events'][0]
            elif modification=='overlap':r['events'][1]['capture_start_s']=r['events'][0]['capture_start_s'];r['events'][1]['capture_stop_s']=r['events'][0]['capture_stop_s']
            else:r['all_labels_and_model_errors_unread']=False
            with self.assertRaises(ValueError):validate_events(r)

    def test_label_clock_rollover_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'range.txt'
            path.write_text('Jday Time Duration Range(km)\n131 23:15 0 8.0\n131 23:59 44 2.0\n132 00:00 45 1.9\n')
            times,values=range_table(path)
            np.testing.assert_array_equal(times,[0,2640,2700])
            np.testing.assert_array_equal(values,[8,2,1.9])
            path.write_text('Jday Time Duration Range(km)\n131 23:15 0 8.0\n131 23:17 1 7.0\n')
            with self.assertRaises(ValueError):range_table(path)

    def test_receiver_midpoint_proxy_does_not_use_emission_time(self):
        _,windows=validate_events(self.report)
        for e,(a,b) in zip(self.report['events'],windows,strict=True):
            self.assertAlmostEqual((a+b)/3000,e['arrival_track_start_s']+2.5,places=8)


if __name__=='__main__':unittest.main()
