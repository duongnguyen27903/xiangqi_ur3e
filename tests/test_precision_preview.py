import unittest, tempfile
from pathlib import Path
from unittest.mock import Mock, patch
from contextlib import nullcontext
import numpy as np
from robot_controller.precision_model import PrecisionModel, scene_from_snapshot, Piece, box_gap
from robot_controller.precision_preview import PrecisionPreview
from robot_controller.offline_planner import HOME, fk

class PrecisionTests(unittest.TestCase):
    def test_separate_fingers_follow_opening(self):
        q=HOME
        a=dict(PrecisionModel(.00675,.01,opening_mm=30).tool_boxes(q))
        b=dict(PrecisionModel(.00675,.01,opening_mm=60).tool_boxes(q))
        self.assertAlmostEqual(np.linalg.norm((a['finger_left'][0]+a['finger_left'][1]-b['finger_left'][0]-b['finger_left'][1])/2),.015)
        np.testing.assert_allclose(a['body'],b['body'])
    def test_separate_floor(self):
        m=PrecisionModel(.00675,.01)
        self.assertAlmostEqual(m.floor,.00675)
        self.assertAlmostEqual(m.arm.floor,.00675)
    def test_box_gap(self):
        a=(np.zeros(3),np.ones(3));self.assertAlmostEqual(box_gap(a,(np.ones(3)*2,np.ones(3)*3)),np.sqrt(3))
        self.assertLess(box_gap(a,(np.ones(3)*.5,np.ones(3)*1.5)),0)
    def test_missing_scene_is_unknown(self):
        p,s=scene_from_snapshot(None,'reg',32,10);self.assertEqual(p,[]);self.assertEqual(s['status'],'unknown')
    def test_snapshot_mapping_and_stale(self):
        snapshot={'registration_id':'reg','mapping_mode':'board_plane_approximation','candidates':[{'cell':'D4','reference_xyz_mm':[10,-300,6.75]}]}
        p,s=scene_from_snapshot(snapshot,'reg',32,10);self.assertEqual(p[0].xy,(.01,-.3));self.assertEqual(p[0].radius,.016);self.assertEqual(s['status'],'snapshot_unverified')
        with self.assertRaises(ValueError):scene_from_snapshot(snapshot,'old',32,10)
        snapshot['candidates'][0]['ambiguous']=True
        with self.assertRaises(ValueError):scene_from_snapshot(snapshot,'reg',32,10)
    def test_no_authorization_from_diagnostics(self):
        d=PrecisionModel(.00675,.01).diagnose([HOME]);self.assertFalse(d['motion_authorized']);self.assertFalse(d['real_collision_validated'])
    def test_no_target_exemption_for_other_pieces(self):
        # Move obstacle to a finger at HOME; inspect allowed exemption only changes target finger pairs.
        model=PrecisionModel(.00675,.01,[Piece('D4',(0,-.4),.016,.01),Piece('D5',(0,-.4),.016,.01)])
        self.assertEqual(len(model.pieces),2)
        d=model.diagnose([HOME],target='D4',allow_finger_contact=True);self.assertFalse(d['motion_authorized'])
    def test_direct_z_preview_and_wrong_xy(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg=Mock();reg.root=Path(tmp)
            p=np.array([-.066,-.322,.02675,0,3.139,.003]);q=np.array([.95,-1.45,1.94,-2.05,-1.57,-.61]);ref=p.copy();ref[2]=.00675
            reg.load.return_value={'registration_id':'test','cells':[{'cell':'D4','reference_tcp_pose_m_rad':ref.tolist()}]}
            reg.board_settings.return_value={'contact_z_mm':6.75,'piece_height_mm':10}
            hover=Mock();hover.direct_config_status.return_value={'robot_ip':'fake','expected_tcp_offset_m_rad':[0,0,.175,0,0,0]}
            ctl=Mock();hover.receive.return_value=nullcontext(Mock());hover.control.return_value=nullcontext(ctl)
            ctl.getInverseKinematicsHasSolution.return_value=True;ctl.isPoseWithinSafetyLimits.return_value=True;ctl.getInverseKinematics.return_value=q.tolist();ctl.isJointsWithinSafetyLimits.return_value=True
            board=Mock();board.home_q.return_value=HOME
            with patch('robot_controller.precision_preview.motion.state',return_value=(p,q,q*0)):
                result=PrecisionPreview(reg,hover,board).plan('D4',15,60,32)
            self.assertEqual(result['stage'],'precision_preview_ready');self.assertAlmostEqual(result['target_m_rad'][2],.02075);self.assertEqual(result['target_m_rad'][:2],p[:2].tolist());self.assertFalse(result['motion_authorized']);ctl.moveL.assert_not_called();ctl.moveJ.assert_not_called()
            with patch('robot_controller.precision_preview.motion.state',return_value=(p,q,q*0)):
                zero=PrecisionPreview(reg,hover,board).plan('D4',0,40,37)
            self.assertEqual(zero['stage'],'precision_preview_ready')
            self.assertAlmostEqual(zero['target_m_rad'][2],.00575)
            self.assertFalse(zero['motion_authorized']);ctl.moveL.assert_not_called();ctl.moveJ.assert_not_called()
            bad=p.copy();bad[0]+=.01
            with patch('robot_controller.precision_preview.motion.state',return_value=(bad,q,q*0)):
                result=PrecisionPreview(reg,hover,board).plan('D4',15,60,32)
            self.assertEqual(result['stage'],'precision_rejected');self.assertFalse(result['motion_command_attempted'])
