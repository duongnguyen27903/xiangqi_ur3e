import unittest
from robot_controller import test_a0_motion as m

class MotionConfigDiagnostics(unittest.TestCase):
    def test_null_fields_named(self):
        cfg={k:None for k in ('workspace_min_base_m','workspace_max_base_m','min_safe_tcp_z_m','expected_tcp_offset_m_rad')}
        self.assertEqual(set(m.configuration_issues(cfg)),set(cfg))
        with self.assertRaises(ValueError) as exc: m.checked_bounds(cfg,{},100)
        for key in cfg: self.assertIn(key,str(exc.exception))
    def test_bad_vectors(self):
        self.assertIn('expected_tcp_offset_m_rad',m.configuration_issues({'expected_tcp_offset_m_rad':[0,0,0]}))
    def test_verified_inputs_pass_shape_checks(self):
        cfg={'workspace_min_base_m':[-.5,-.6,.05],'workspace_max_base_m':[.5,.1,.5],'min_safe_tcp_z_m':.065,'expected_tcp_offset_m_rad':[0,0,.175,0,0,0]}
        self.assertEqual(m.configuration_issues(cfg),{})
        m.checked_bounds(cfg,{'measured_poses_mm_rad':{'P1':[0,0,10,0,0,0]}},100)
