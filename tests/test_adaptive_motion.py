import json,unittest,tempfile
from pathlib import Path, PureWindowsPath
from unittest.mock import patch
import numpy as np
from robot_controller.adaptive_motion import choose_route,survey_for,RouteRejected
from robot_controller.offline_planner import HOME, fk, load_candidates, ProxyModel
from robot_controller.adaptive_board_test import AdaptiveBoardTest
from robot_controller import motion_cycle as cycle
DATA=json.loads((Path(__file__).resolve().parents[1]/'planner_data/reachability_reference.json').read_text(encoding="utf-8"))
NODES=load_candidates(DATA)
CELLS={r['cell']:np.array(r['pose_m_rad'])-np.array([0,0,.02,0,0,0]) for r in DATA['rows'] if r['z_add_mm']==20}
class RecordedController:
    """Recorded endpoints, not live controller or complete kinematics."""
    def __init__(self):self.moves=[]
    def matches(self,p):
        return [a for row in NODES.values() for a in row if np.max(abs(a.pose-p))<1e-7]
    def getInverseKinematicsHasSolution(self,p,q):return bool(self.matches(p))
    def getInverseKinematics(self,p,q):return min(self.matches(p),key=lambda a:np.linalg.norm(a.q-q)).q.tolist()
    def isPoseWithinSafetyLimits(self,p):return bool(self.matches(p))
    def isJointsWithinSafetyLimits(self,q):return True
    def moveJ(self,*a):self.moves.append(a);return True
class SyntheticController:
    """Pose-as-joints for testing control flow only."""
    def __init__(self,blocked=lambda p:False):self.blocked=blocked;self.moves=[]
    def getInverseKinematicsHasSolution(self,p,q):return not self.blocked(p)
    def getInverseKinematics(self,p,q):return list(p[:3])+CELLS["J0"][3:].tolist()
    def isPoseWithinSafetyLimits(self,p):return not self.blocked(p)
    def isJointsWithinSafetyLimits(self,q):return True
class ClearModel:
    def check(self,q):return .1,'synthetic'
class AdaptiveTests(unittest.TestCase):
    def test_a0_from_home_preferred_100_adjusts_to_50(self):
        ctl=RecordedController();p,work,h,attempts=choose_route(ctl,fk(HOME),HOME,HOME,CELLS,NODES,DATA,'A0',None,100,100,6.75,10)
        self.assertEqual((work,h),(50,50));self.assertEqual(p.legs[0].kind,'J');self.assertAlmostEqual(p.legs[0].pose[2],.05675);self.assertFalse(ctl.moves)
        self.assertTrue(any(x['status']=='survey_rejected_work' for x in attempts))
    def test_j0_from_home_preferred_100_adjusts_to_50(self):
        ctl=RecordedController();p,work,h,_=choose_route(ctl,fk(HOME),HOME,HOME,CELLS,NODES,DATA,'J0',None,100,100,6.75,10)
        self.assertEqual((work,h),(50,50));self.assertFalse(ctl.moves)
    def test_j8_to_j0_uses_50(self):
        pos=CELLS['J8'].copy();pos[2]+=.02
        ctl=SyntheticController();p,work,h,_=choose_route(ctl,pos,pos,HOME,CELLS,NODES,DATA,'J0',None,20,100,6.75,10,model=ClearModel())
        self.assertEqual((work,h),(20,50));self.assertEqual([l.kind for l in p.legs],['L','L','L']);self.assertAlmostEqual(p.legs[1].pose[2],.05675)
    def test_cycle_keeps_requested_height_and_returns_home(self):
        pos=CELLS['J8'].copy();pos[2]+=.02
        ctl=SyntheticController();p,work,h,_=choose_route(ctl,pos,pos,HOME,CELLS,NODES,DATA,'J8','J0',20,100,6.75,10,model=ClearModel())
        self.assertEqual((work,h),(20,50));np.testing.assert_allclose(p.legs[-1].q,HOME)
        with self.assertRaises(RouteRejected):choose_route(ctl,pos,pos,HOME,CELLS,NODES,DATA,'J8','J0',100,100,6.75,10,model=ClearModel())
    def test_native_failure_tries_lower_transit(self):
        pos=CELLS['J8'].copy();pos[2]+=.02
        ctl=SyntheticController(lambda p:p[2]>.05)
        p,work,h,_=choose_route(ctl,pos,pos,HOME,CELLS,NODES,DATA,'J0',None,20,100,6.75,10,model=ClearModel())
        self.assertEqual(h,30)
    def test_proxy_rejects_no_motion(self):
        class Bad:
            def check(self,q):return .001,'shoulder/tool'
        ctl=RecordedController()
        with self.assertRaises(RouteRejected) as e:choose_route(ctl,fk(HOME),HOME,HOME,CELLS,NODES,DATA,'A0',None,100,100,6.75,10,model=Bad())
        self.assertTrue(any('shoulder/tool' in x.get('reason','') for x in e.exception.attempts));self.assertFalse(ctl.moves)
    def test_boundary_hover_tries_higher_without_lowering_margin(self):
        class PlaneModel:
            def check(self,q):return float(q[2])-.01678,'tool/plane'
        pos=CELLS['J8'].copy();pos[2]+=.05
        ctl=SyntheticController()
        p,work,h,attempts=choose_route(ctl,pos,pos,HOME,CELLS,{}, {'seeds':[]},'J0',None,15,30,6.75,10,model=PlaneModel())
        self.assertEqual(work,20)
        self.assertTrue(any('4.97 mm' in a.get('reason','') for a in attempts))
        self.assertGreaterEqual(min(l.gap_mm for l in p.legs),5)
        self.assertFalse(ctl.moves)
        with self.assertRaises(RouteRejected) as err:
            choose_route(ctl,pos,pos,HOME,CELLS,{}, {'seeds':[]},'J8','J0',15,30,6.75,10,model=PlaneModel())
        self.assertEqual({a['work_z_add_mm'] for a in err.exception.attempts},{15})
        self.assertFalse(ctl.moves)
    def test_survey_registration_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'planner_data').mkdir();(root/'planner_data/reachability_reference.json').write_text(json.dumps(DATA), encoding="utf-8")
            self.assertEqual(survey_for(root,DATA['registration_id'],[0,0,.175,0,0,0],DATA['robot_ip'],CELLS)[2],'planner_data/reachability_reference.json')
            with self.assertRaises(RouteRejected):survey_for(root,'wrong',[0,0,.175,0,0,0],DATA['robot_ip'],CELLS)
    def test_survey_windows_relative_path_serialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rel in ('planner_data/reachability_reference.json', 'calibration_v7/reachability/reachability.json'):
                path=root/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(DATA),encoding='utf-8')
                with patch.object(Path,'relative_to',return_value=PureWindowsPath(rel)):
                    self.assertEqual(survey_for(root,DATA['registration_id'],[0,0,.175,0,0,0],DATA['robot_ip'],CELLS)[2],rel)
    def test_no_execution_without_valid_review(self):
        b=object.__new__(AdaptiveBoardTest);b.pending=None;b.last=None
        self.assertFalse(b.execute_reviewed('fake',True)['motion_command_attempted'])
        b.pending=('valid',);self.assertFalse(b.execute_reviewed('valid',False)['motion_command_attempted']);self.assertEqual(b.pending,('valid',))
        self.assertTrue(b.can_review('valid'))
        self.assertFalse(b.execute_reviewed('stale',True)['motion_command_attempted']);self.assertEqual(b.pending,('valid',))
    def test_clear_invalidates_pending(self):
        b=object.__new__(AdaptiveBoardTest);b.pending=('valid',);b.last={}
        b.clear();self.assertFalse(b.can_review('valid'));self.assertIsNone(b.last)
    def test_confirmed_token_is_consumed_before_execution(self):
        b=object.__new__(AdaptiveBoardTest);b.pending=('valid',None,{},None,None,.25,False,'A0',None,None,None,None,.15);b.last=None
        result=b.execute_reviewed('valid',True)
        self.assertFalse(result['motion_command_attempted']);self.assertIsNone(b.pending)
        self.assertFalse(b.execute_reviewed('valid',True)['motion_command_attempted'])
    def test_start_changed_before_execution(self):
        ctl=RecordedController();p,_,_,_=choose_route(ctl,fk(HOME),HOME,HOME,CELLS,NODES,DATA,'A0',None,100,100,6.75,10)
        with self.assertRaises(RuntimeError):p.recheck(fk(HOME),HOME+.1,p.legs[0])
        self.assertFalse(ctl.moves)
