import unittest
from vision.project_datum import project_datum, reference_z_mm
from robot_controller.cycle_preflight import compare_contact_candidate

class ProjectDatumTests(unittest.TestCase):
    def test_declared_datum(self):
        d=project_datum()
        self.assertEqual(reference_z_mm(),5.75)
        self.assertFalse(d['physical_surface_validated'])
        self.assertFalse(d['motion_authorized'])
    def test_diagnostic_only(self):
        plan={'pick_pose_m_rad':[0,0,.006054,0,0,0], 'place_pose_m_rad':[0,0,.006048,0,0,0], 'measured_contact_reference':{'reference_z_mm':6.46}}
        d=compare_contact_candidate(plan)
        self.assertAlmostEqual(d['below_measured_min_mm'],.71)
        self.assertFalse(d['motion_authorized'])
        self.assertEqual(plan['pick_pose_m_rad'][2],.006054)
