import copy,json,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
from robot_controller.adaptive_corner_test import AdaptiveCornerTest
from robot_controller.offline_planner import HOME,fk
from test_adaptive_motion import SyntheticController,ClearModel

DATA=json.loads((Path(__file__).resolve().parents[1]/'config/pendant_corners_20261203.json').read_text(encoding="utf-8"))
class Reg:
    def __init__(self,root):self.root=root;self.data=copy.deepcopy(DATA);self.lock={'lock_id':'one'};self.bound=None
    def dataset(self):return self.data
    def identity(self):
        if self.lock is None:raise ValueError('no lock')
        return self.lock
    def board_settings(self):return {'contact_z_mm':6.75,'piece_height_mm':10.}
    def load(self):raise AssertionError('Must not load registered board before P confirmation')
    def bind(self,p,confirmed,allow_saved_lock=False):
        assert confirmed and allow_saved_lock;self.bound=p;return {'mapping':{'A0':p}},[]
class Hover:
    def __init__(self,root,ctl):self.directory=root/'corners';self.ctl=ctl;self.last_reached=None
    def direct_config_status(self):return {'robot_ip':'192.168.1.10','expected_tcp_offset_m_rad':[0,0,.175,0,0,0]}
    @contextmanager
    def receive(self,ip):yield object()
    @contextmanager
    def control(self,ip):yield self.ctl
    def check_tcp(self,ctl,expected):pass
    def robot_snapshot(self,rr):return {}
class CornerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);(root/'config').mkdir();(root/'config/board_test.yaml').write_text('home_q_deg: [0,-90,0,-90,0,0]\ntransit_z_add_mm: 100\n', encoding="utf-8")
        self.reg=Reg(root);self.ctl=SyntheticController(lambda p:p[2]>.061)
        self.h=Hover(root,self.ctl);self.obj=AdaptiveCornerTest(self.reg,self.h)
        # This fake controller tests control flow only. Preserve each requested orientation.
        self.ctl.getInverseKinematics=lambda p,q:list(p)
        self.p=fk(HOME);self.q=HOME.copy()
        self.addCleanup(patch.stopall)
        patch('robot_controller.adaptive_corner_test.ProxyModel',return_value=ClearModel()).start()
        patch('robot_controller.adaptive_board_test.motion.state',side_effect=lambda *a:(self.p.copy(),self.q.copy(),np.zeros(6))).start()
    def test_four_raw_corners_and_native_height_fallback(self):
        for cell in self.reg.data['poses']:
            with self.subTest(cell=cell):
                log=self.obj.plan(cell,100,.1)
                self.assertNotIn('error',log);self.assertEqual(log['stage'],'review_required')
                self.assertEqual(log['selected_z_add_mm'],50);self.assertEqual(log['transit_z_add_mm'],50)
                self.assertEqual(log['planned_route'][0]['type'],'J')
                raw=np.array(DATA['poses'][cell]);raw[:3]/=1000;raw[2]+=.05
                np.testing.assert_allclose(log['target_m_rad'],raw)
                self.assertEqual(log['survey_source'],'live_native_raw_P');self.assertFalse(log['motion_command_attempted'])
    def test_missing_confirmation_keeps_plan(self):
        log=self.obj.plan('P1',100,.1);token=log['plan_id']
        self.assertFalse(self.obj.execute_reviewed(token,False)['motion_command_attempted']);self.assertTrue(self.obj.can_review(token))
    def test_lock_change_rejects_execution(self):
        log=self.obj.plan('P1',100,.1);self.reg.lock={'lock_id':'two'}
        out=self.obj.execute_reviewed(log['plan_id'],True)
        self.assertFalse(out['motion_command_attempted']);self.assertIn('changed',out['error']);self.assertIsNone(self.obj.pending)
    def test_no_lock_plan_allowed_but_binding_not_allowed(self):
        self.reg.lock=None;log=self.obj.plan('P1',100,.1);self.assertNotIn('error',log)
        self.obj.last={**log,'actual_q_rad':self.q.tolist()}
        with self.assertRaises(ValueError):self.obj.confirm_corner('P1',100)
    def test_confirmation_uses_selected_height_and_original_request(self):
        log=self.obj.plan('P2',100,.1);self.p=np.array(log['target_m_rad']);self.q=self.p.copy()
        self.obj.last={**log,'actual_q_rad':self.q.tolist()}
        with self.assertRaises(ValueError):self.obj.confirm_corner('P2',50)
        self.obj.confirm_corner('P2',100);self.assertEqual(self.reg.bound,'P2');self.assertIsNone(self.obj.last)
    def test_robot_moved_before_binding(self):
        log=self.obj.plan('P1',100,.1);self.obj.last={**log,'actual_q_rad':self.q.tolist()}
        with self.assertRaisesRegex(ValueError,'không còn'):self.obj.confirm_corner('P1',100)
    def test_high_speed_preview_cannot_execute(self):
        log=self.obj.plan('P1',100,3.,joint_speed=3.14)
        self.assertEqual(log['stage'],'speed_preview_only');self.assertIsNone(log['plan_id']);self.assertIsNone(self.obj.pending)
    def test_proxy_failure_no_plan(self):
        class Bad:
            def check(self,q):return 0.,'test collision'
        with patch('robot_controller.adaptive_corner_test.ProxyModel',return_value=Bad()):log=self.obj.plan('P1',100,.1)
        self.assertIn('error',log);self.assertFalse(log['motion_command_attempted']);self.assertIsNone(self.obj.pending)
