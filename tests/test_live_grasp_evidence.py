import json,tempfile,unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np
from robot_controller.live_grasp_evidence import capture
from robot_controller.grasp_verification import simulated_feedback
from vision.contact_reference import fit_contact_reference
ROOT=Path(__file__).resolve().parents[1]
class LiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.directory=Path(t.name)
        self.data=json.loads((ROOT/'tests/fixtures/v727/taught.json').read_text(encoding="utf-8"))
        ref=fit_contact_reference(json.loads((ROOT/'config/pendant_corners_20261203.json').read_text(encoding="utf-8")))
        key={k:self.data[k] for k in ('registration_id','robot_ip','expected_tcp_offset_m_rad')}
        self.pp=Mock(directory=self.directory);self.pp.context.return_value=({'measured_contact_reference':ref},key);self.pp.load.return_value=self.data
        self.grip=Mock(config=tuple(self.data['device']['connection']),uncertain=False)
        self.hover=Mock();self.hover.receive.return_value=nullcontext(Mock());self.hover.robot_snapshot.return_value={'robot_mode':7,'safety_mode':1}
        self.p=np.array(self.data['samples']['pick']['tcp_m_rad']);self.q=np.array(self.data['samples']['pick']['q_rad']);self.state=(self.p,self.q,np.zeros(6))
    def test_reads_only_and_records(self):
        self.grip.inspect.return_value=simulated_feedback(self.data,'pick','normal')
        with patch('robot_controller.live_grasp_evidence.motion.state',return_value=self.state):
            result=capture(self.pp,self.grip,self.hover,'pick')
        self.assertEqual(result['evidence']['classification'],'grasp_candidate')
        self.assertEqual(result['reference_z_min_mm'],6.46)
        self.assertFalse(result['motion_authorized']); self.assertFalse(result['gripper_actuated']); self.assertFalse(result['active_tcp_verified_by_this_read'])
        self.assertEqual(json.loads(Path(result['record_path']).read_text(encoding="utf-8")),result)
        self.hover.control.assert_not_called();self.grip.move.assert_not_called()
    def test_movement_during_capture_rejected(self):
        self.grip.inspect.return_value=simulated_feedback(self.data,'pick','normal')
        with patch('robot_controller.live_grasp_evidence.motion.state',side_effect=[self.state,(self.p,self.q+.01,np.zeros(6))]):
            with self.assertRaises(RuntimeError):capture(self.pp,self.grip,self.hover,'pick')
        self.assertFalse((self.directory/'live_evidence').exists())
    def test_simulation_is_not_live(self):
        self.grip.config=('simulation','COM3',2,115200)
        with self.assertRaises(ValueError):capture(self.pp,self.grip,self.hover,'pick')
        self.hover.receive.assert_not_called()
    def test_no_piece_classified_without_motion(self):
        self.grip.inspect.return_value=simulated_feedback(self.data,'pick','miss')
        with patch('robot_controller.live_grasp_evidence.motion.state',return_value=self.state):
            result=capture(self.pp,self.grip,self.hover,'pick')
        self.assertEqual(result['evidence']['classification'],'miss_candidate');self.grip.move.assert_not_called()
