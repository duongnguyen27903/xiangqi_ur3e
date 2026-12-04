import json
import unittest
from pathlib import Path
import numpy as np
from robot_controller import test_a0_motion as m

class AutoConfig(unittest.TestCase):
    def setUp(self):
        self.data={'measured_poses_mm_rad':json.loads((Path(__file__).resolve().parents[1]/'config/pendant_corners_20261203.json').read_text(encoding="utf-8"))['poses']}
    def test_legacy_nulls(self):
        cfg,sources=m.resolve_config(dict.fromkeys(['workspace_min_base_m','workspace_max_base_m','min_safe_tcp_z_m','expected_tcp_offset_m_rad']),self.data)
        self.assertEqual(m.configuration_issues(cfg),{})
        self.assertEqual(cfg['expected_tcp_offset_m_rad'],[0,0,.175,0,0,0])
        self.assertEqual(sources['expected_tcp_offset_m_rad'],'user_confirmed_tcp')
        bounds=m.checked_bounds(cfg,self.data,100)
        for p in self.data['measured_poses_mm_rad'].values():
            raw=np.array(p);raw[:3]/=1000
            self.assertTrue(m.inside(m.target_for(raw,100),bounds))
            self.assertFalse(m.inside(raw,bounds))
    def test_no_silent_override(self):
        cfg,_=m.resolve_config({'expected_tcp_offset_m_rad':[0,0,.18,0,0,0]},self.data)
        self.assertEqual(cfg['expected_tcp_offset_m_rad'][2],.18)
        cfg,_=m.resolve_config({'expected_tcp_offset_m_rad':[0,0,0]},self.data)
        self.assertIn('expected_tcp_offset_m_rad',m.configuration_issues(cfg))
    def test_no_dataset_rejected(self):
        with self.assertRaises(ValueError):m.resolve_config({}, {})
