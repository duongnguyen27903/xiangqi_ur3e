import tempfile, unittest, time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from robot_controller.alternative_preview import AlternativePlanner, choose_alternative_preview, MarginModel, geometry_diagnostics
from robot_controller.adaptive_motion import RouteRejected
from robot_controller.offline_planner import HOME, rrt_connect
from test_adaptive_motion import SyntheticController, ClearModel
import test_adaptive_corner_test as corner_fixture

class AlternativeTests(unittest.TestCase):
    def setUp(self):
        self.pos=np.array([.1,-.3,.05675,0,3.139,.003]);self.q=self.pos.copy()
        self.target=np.array([.2,-.3,.00675,0,3.139,.003]); self.ctl=SyntheticController()
        self.ctl.getInverseKinematics=lambda p,q:list(p)
    def test_exact_work_height_and_no_commands(self):
        pl,work,h,attempts=choose_alternative_preview(self.ctl,self.pos,self.q,HOME,{'F0':self.target},{},{},'F0',None,20,50,6.75,10,model=ClearModel())
        self.assertEqual((work,h),(20,50));self.assertAlmostEqual(pl.legs[-1].pose[2],.02675)
        self.assertEqual(pl.report()[0]['type'],'PREVIEW_J_PATH');self.assertFalse(pl.report()[0]['motion_authorized']);self.assertFalse(self.ctl.moves)
        with self.assertRaises(RuntimeError):pl.recheck(None,None,None)
    def test_margin_is_not_relaxed(self):
        class Bad:
            def check(self,q):return .00421,'shoulder/tool'
        with self.assertRaises(RouteRejected):choose_alternative_preview(self.ctl,self.pos,self.q,HOME,{'F0':self.target},{},{},'F0',None,20,50,6.75,10,model=Bad(),budget_s=1)
        self.assertFalse(self.ctl.moves)
    def test_native_limits_reject_path(self):
        self.ctl.isJointsWithinSafetyLimits=lambda q:not .13<q[0]<.17
        with self.assertRaises(RouteRejected):choose_alternative_preview(self.ctl,self.pos,self.q,HOME,{'F0':self.target},{},{},'F0',None,20,50,6.75,10,model=ClearModel(),budget_s=1)
    def test_rrt_waypoints_rechecked(self):
        class Obstacle:
            def check(self,q):return (.001 if .125<q[0]<.175 and q[1]<-.28 else .020),'shoulder/tool'
        end=self.target.copy();end[2]=self.pos[2]
        pl=AlternativePlanner(self.ctl,self.pos,self.q,HOME,self.pos[2],Obstacle(),lambda *_:[],deadline=time.monotonic()+5,allow_rrt=True)
        a=self.q.copy();a[1]=-.24;b=end.copy();b[1]=-.24
        with patch('robot_controller.alternative_preview.rrt_connect',return_value=[self.q,a,b,end]) as rrt:
            pl.joint_candidate('transfer',end,end)
        rrt.assert_called_once();r=pl.report()[0]
        self.assertEqual(len(r['preview_joint_waypoints_rad']),4);self.assertGreaterEqual(r['min_proxy_gap_mm'],5)
        self.assertFalse(self.ctl.moves)
    def test_rrt_real_synthetic_obstacle(self):
        class Obstacle:
            def check(self,q):return (.001 if .125<q[0]<.175 and -.36<q[1]<-.24 else .020),'shoulder/tool'
        a=self.q.copy();b=a.copy();b[0]=.2
        guard=MarginModel(Obstacle(),.005,time.monotonic()+3)
        path=rrt_connect(guard,a,b,iterations=100)
        self.assertIsNotNone(path);self.assertGreater(len(path),2)
    def test_survey_exclusion_preserved(self):
        with self.assertRaisesRegex(RouteRejected,'survey'):choose_alternative_preview(self.ctl,self.pos,self.q,HOME,{'F0':self.target},{('F0',20):[]},{},'F0',None,20,50,6.75,10,model=ClearModel())
    def test_geometry_diagnostic_unknown_scene(self):
        route=[{'sampled_q_rad':[HOME.tolist()]}]
        result=geometry_diagnostics(route,6.75,10)
        self.assertIn('unknown',result['scene']);self.assertFalse(route[0]['precision_geometry']['motion_authorized'])

# Reuse fixture without inheriting its test cases.
class AlternateBoardIntegration(unittest.TestCase):
    setUp=corner_fixture.CornerTests.setUp
    def test_fallback_has_no_execution_token(self):
        old=RouteRejected('old rejection');old.attempts=[{'reason':'P1_transfer_L: Proxy clearance 3.45 mm at shoulder/tool'}]
        self.ctl.blocked=lambda p:False
        with patch('robot_controller.adaptive_board_test.choose_route',side_effect=old):
            result=self.obj.plan('P1',20,.1)
        self.assertNotIn('error',result);self.assertEqual(result['stage'],'alternate_preview_only');self.assertIsNone(result['plan_id']);self.assertIsNone(self.obj.pending)
        self.assertFalse(result['motion_command_attempted']);self.assertFalse(self.obj.execute_reviewed('fake',True)['motion_command_attempted']);self.assertFalse(self.ctl.moves)
    def test_low_approach_rejection_does_not_trigger_fallback(self):
        old=RouteRejected('old rejection');old.attempts=[{'reason':'P1_lower: Proxy clearance 4.96 mm at tool/plane'}]
        with patch('robot_controller.adaptive_board_test.choose_route',side_effect=old),patch('robot_controller.adaptive_board_test.choose_alternative_preview') as alt:
            result=self.obj.plan('P1',20,.1)
        alt.assert_not_called();self.assertIn('error',result);self.assertIsNone(self.obj.pending)
