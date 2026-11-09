import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scripts.data_processing.niu2019_source import environment_draws, acoustic_inputs, checked_pressure, load_plan


class SourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        default_plan = root/'scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/niu2019/physical-plan-accepted-v2.json'
        cls.plan = json.loads(Path(os.environ.get('NIU_PHYSICAL_PLAN', default_plan)).read_text())
        cls.base = Path(os.environ.get('NIU_BASE_ENV', root/'simulation/kraken/input_kraken.env')).read_text()

    def test_full_env_draw_reproducible_disjoint_split(self):
        envs = environment_draws(self.plan, 'formal')
        self.assertEqual(envs, environment_draws(self.plan, 'formal'))
        self.assertEqual(len(envs), 24)
        self.assertEqual([sum(e['split'] == s for e in envs) for s in ('train','val','test')], [16,4,4])
        self.assertEqual(len({tuple(e['parameters'].values()) for e in envs}), 24)
        for env in envs:
            for key, value in env['parameters'].items():
                low, high = [self.plan['independent_uniform_priors'][key][k] for k in ('low','high')]
                self.assertTrue(low <= value <= high)

    def test_gate_contains_every_bound_and_ssp_is_not_scaled(self):
        envs = environment_draws(self.plan, 'gate')
        self.assertEqual(len(envs), 15)
        for env in envs:
            text, flp = acoustic_inputs(self.base, env['parameters'], 200, [2,54,60], [.5,1,10])
            self.assertIn('  200.162    1488.26 /', text)
            self.assertIn('  1.38565    1521.91 /', text)
            self.assertEqual(text.splitlines()[3], "'CVF'")
            self.assertEqual(text.splitlines()[-2:], ['1','212.25'])
            self.assertIn('0.5 1 10', flp)
        for key in self.plan['draw_order']:
            seen = [e['parameters'][key] for e in envs]
            self.assertIn(self.plan['independent_uniform_priors'][key]['low'], seen)
            self.assertIn(self.plan['independent_uniform_priors'][key]['high'], seen)

    def test_reject_receiver_out_of_water_no_redraw(self):
        p = environment_draws(self.plan, 'gate')[0]['parameters']; p['water_depth_m'] = 212.25
        with self.assertRaises(ValueError): acoustic_inputs(self.base, p, 200, [2], [.5])

    def field(self):
        return SimpleNamespace(frequencies_hz=np.array([200.]), source_depths_m=np.array([2.,54.,60.]),
                               receiver_depths_m=np.array([212.25]), ranges_m=np.array([500.,1000.,10000.]),
                               pressure=np.ones((1,3,1,3), np.complex64))

    def test_coordinates_and_no_array_normalization(self):
        field = self.field(); field.pressure *= 3+4j
        np.testing.assert_array_equal(checked_pressure(field, 200, [2,54,60], [.5,1,10]), np.full(9,3+4j))

    def test_reject_wrong_frequency_depth_range_or_invalid_pressure(self):
        for key, value in [('frequencies_hz',np.array([201.])), ('source_depths_m',np.array([2.,60.,54.])),
                           ('receiver_depths_m',np.array([200.])), ('ranges_m',np.array([500.,1000.,9999.])),
                           ('pressure',np.zeros((1,3,1,3),np.complex64)), ('pressure',np.full((1,3,1,3),np.nan,np.complex64))]:
            field = self.field(); setattr(field,key,value)
            with self.assertRaises(ValueError): checked_pressure(field,200,[2,54,60],[.5,1,10])

    def test_unknown_plan_fields_fail_before_dependencies(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.json'; path.write_text('{"schema":"wrong","guessed":1}')
            with self.assertRaises(ValueError): load_plan(path)


if __name__ == '__main__': unittest.main()
