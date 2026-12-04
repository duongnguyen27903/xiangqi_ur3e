import unittest,json
from pathlib import Path
import numpy as np
from vision.pendant_preview import candidate_table,attach_pixels,MAPPINGS
from vision.fixed_camera import matrix
ROOT=Path(__file__).resolve().parents[1]
class PendantPreviewTest(unittest.TestCase):
    def setUp(self): self.data=json.loads((ROOT/'config/pendant_corners_20261203.json').read_text(encoding="utf-8"))
    def test_mappings(self):
        for a0 in MAPPINGS:
            d=candidate_table(self.data,a0)
            self.assertEqual(len(d['cells']),90)
            self.assertEqual(d['mapping']['A0'],a0)
            self.assertAlmostEqual(d['step_col_mm'],42.32674,places=4)
            self.assertAlmostEqual(d['step_row_mm'],42.44511,places=4)
            self.assertAlmostEqual(d['fit_rms_mm'],.30432054,places=4)
            self.assertFalse(d['motion_authorized']); self.assertFalse(d['coordinate_validation_pass'])
            self.assertLess(d['rotation_difference_max_deg'],2)
    def test_new_pendant_measurements_and_joint_turns(self):
        self.assertEqual(self.data['measurement_date'],'2026-12-04')
        self.assertEqual(self.data['poses'],{
            'P1':[192.37,-485.72,6.54,0,3.139,.003],
            'P2':[-189.30,-493.74,6.55,0,3.139,.003],
            'P3':[-197.30,-155.76,6.48,0,3.139,.003],
            'P4':[184.85,-146.65,6.46,.004,-3.127,.006]})
        self.assertEqual(self.data['measured_joint_deg']['P2'][-1],324.83)
        self.assertEqual(self.data['measured_joint_deg']['P3'][-1],277.04)
        self.assertFalse(self.data['motion_authorized'])

    def test_fixed6(self):
        d=candidate_table(self.data,'P3','fixed6')
        self.assertTrue(all(r['reference_xyz_mm'][2]==6 for r in d['cells']))
        self.assertEqual(self.data['poses']['P2'][2],6.55)
    def test_camera(self):
        p=[[100,100],[500,100],[100,550],[500,550]]
        d=attach_pixels(candidate_table(self.data,'P3'),matrix(p,(640,640)))
        np.testing.assert_allclose(d['cells'][0]['pixel_uv'],p[0]); np.testing.assert_allclose(d['cells'][-1]['pixel_uv'],p[-1])
    def test_no_mapping(self):
        with self.assertRaises(ValueError): candidate_table(self.data,None)
