import json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
from robot_controller.cycle_preflight import review,feedback_after_move,compare_contact_candidate
from robot_controller.grasp_verification import simulated_feedback
from robot_controller.cycle_preview import digest
from robot_controller.piece_spec import PIECE_DIAMETER_MM,PIECE_HEIGHT_MM
ROOT=Path(__file__).resolve().parents[1]
class PreflightTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.pp=Mock(directory=Path(t.name))
        folder=ROOT/'tests/fixtures/v727'
        self.taught=json.loads((folder/'taught.json').read_text(encoding="utf-8"))
        self.plan=json.loads((folder/'last_preview.json').read_text(encoding="utf-8"))
        self.plan.update(registration_id=self.taught['registration_id'],taught_digest=digest(self.taught),piece_diameter_mm=PIECE_DIAMETER_MM)
        self.pp.load.return_value=self.taught
    def test_review_stays_blocked(self):
        r=review(self.pp,self.plan)
        self.assertFalse(r['motion_authorized']);self.assertFalse(r['motion_command_attempted']);self.assertTrue(r['audit']['blockers'])
        self.assertEqual(json.loads((self.pp.directory/'last_cycle_preflight.json').read_text(encoding="utf-8")),r)
        self.pp.grip.move.assert_not_called()
    def test_feedback_uses_already_received_state(self):
        for phase,scenario,classification in [('pick','normal','grasp_candidate'),('pick','miss','miss_candidate'),('place','normal','release_candidate')]:
            info=simulated_feedback(self.taught,phase,scenario)
            r=feedback_after_move(self.pp,info,info['motion']['target_mm'])
            self.assertEqual(r['classification'],classification);self.assertFalse(r['motion_authorized'])
        self.pp.grip.inspect.assert_not_called();self.pp.grip.move.assert_not_called()
    def test_not_matching_target_or_simulation(self):
        info=simulated_feedback(self.taught,'pick','normal')
        self.assertIsNone(feedback_after_move(self.pp,info,130))
        info['connection']=['simulation','COM3',2,115200]
        self.assertIsNone(feedback_after_move(self.pp,info,33))
    def test_diagnostic_error_not_relabelled_as_failed_command(self):
        info=simulated_feedback(self.taught,'pick','normal');self.pp.load.side_effect=ValueError('missing calibration')
        self.assertEqual(feedback_after_move(self.pp,info,33)['classification'],'unknown')
    def test_candidate_never_changes_motion_target(self):
        self.plan['measured_contact_reference']={'reference_z_mm':6.46}
        before=json.dumps(self.plan,sort_keys=True)
        c=compare_contact_candidate(self.plan)
        self.assertAlmostEqual(c['below_measured_min_mm'],.71)
        self.assertFalse(c['motion_authorized'])
        self.assertEqual(before,json.dumps(self.plan,sort_keys=True))
    def test_measured_piece(self):
        self.assertEqual((PIECE_DIAMETER_MM,PIECE_HEIGHT_MM),(37,10))
