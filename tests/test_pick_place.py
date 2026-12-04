import tempfile, unittest, json
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import Mock, patch
import numpy as np
from robot_controller.pick_place import PickPlace
from robot_controller import motion_cycle as cycle

HOME=np.array([0,-np.pi/2,0,-np.pi/2,0,0])
P=np.array([.1,-.3,.012,0,-np.pi,0])
Q=np.array([.1,-.3,.012,0,-np.pi,0])

class FakeController:
    def __init__(self):self.moves=[];self.queries=[]
    def getInverseKinematicsHasSolution(self,p,q):self.queries.append(p);return p[2]<=.07
    def getInverseKinematics(self,p,q):return [*p[:3],0,-np.pi,0]
    def isPoseWithinSafetyLimits(self,p):return p[2]<=.07
    def isJointsWithinSafetyLimits(self,q):return True
    def moveL(self,*a):self.moves.append(a);raise AssertionError('movement')
    def moveJ(self,*a):self.moves.append(a);raise AssertionError('movement')
class ClearModel:
    def __init__(self,*a):pass
    def check(self,q):return .1,'fake'

class PickPlaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.reg=Mock();self.reg.root=Path(self.tmp.name)
        self.cells={'E4':[.1,-.3,.00675,0,-np.pi,0],'E5':[.1,-.26,.00675,0,-np.pi,0]}
        self.reg.load.return_value={'registration_id':'abc','cells':[{'cell':c,'reference_tcp_pose_m_rad':p} for c,p in self.cells.items()], 'step_col_mm':42,'step_row_mm':42}
        self.hover=Mock();self.hover.direct_config_status.return_value={'robot_ip':'fake','expected_tcp_offset_m_rad':[0,0,.175,0,0,0]}
        self.hover.receive.side_effect=lambda ip:nullcontext(Mock()); self.ctl=FakeController();self.hover.control.side_effect=lambda ip:nullcontext(self.ctl)
        self.grip=Mock();self.grip.config=('hardware','COM3',2,115200);self.grip.uncertain=False;self.grip.blocks_arm.return_value=False
        self.info={'verified':True,'normal_mode':True,'limits_mm':[1,130],'connection':list(self.grip.config),'firmware':[2,4,6], 'offset_mm':0,'motion':{'speed_mm_s':10,'force_percent':10},'status':{'ready':True,'position_mm':35,'object_state':'CONTACT'}}
        self.grip.inspect.return_value=self.info
        self.board=Mock();self.board.home_q.return_value=HOME;self.board.settings.return_value=(100,5)
        self.board.planning_context.return_value=('abc',self.cells,{'contact_z_mm':6.75,'piece_height_mm':10},{'seeds':[]},{},'',None)
        self.pp=PickPlace(self.reg,self.hover,self.board,self.grip)
    def teach_both(self):
        with patch('robot_controller.pick_place.motion.state',return_value=(P,Q,Q*0)):
            self.pp.teach('pick','E4',60,30,True)
            self.info['status']['position_mm']=60
            self.pp.teach('place','E4',60,30,True)
    def test_teach_is_read_only(self):
        self.teach_both(); d=self.pp.load();self.assertEqual(set(d['samples']),{'pick','place'});self.assertFalse(d['motion_authorized']);self.grip.move.assert_not_called();self.hover.control.assert_not_called()
        a,b=self.pp.targets(self.reg.load(),d,'E4','E5');self.assertAlmostEqual(a[2],.012);self.assertAlmostEqual(b[2],.012);self.assertAlmostEqual(b[1],-.26)
    def test_xy_teaching_error_not_transferred(self):
        self.teach_both(); data=self.pp.load();data['samples']['pick']['offset_xyz_mm'][0]=8
        a,_=self.pp.targets(self.reg.load(),data,'E4','E5');self.assertAlmostEqual(a[0],.1)
    def test_require_confirmation(self):
        with self.assertRaises(ValueError): self.pp.teach('pick','E4',60,30,False)
        self.grip.inspect.assert_not_called()
    def test_stale_registration(self):
        self.teach_both();self.reg.load.return_value['registration_id']='new'
        with self.assertRaises(ValueError):self.pp.load()
    def test_changed_settings_clear_other_sample(self):
        self.teach_both();self.info['motion']['force_percent']=20
        with patch('robot_controller.pick_place.motion.state',return_value=(P,Q,Q*0)):
            self.pp.teach('place','E4',60,30,True)
        self.assertEqual(set(self.pp.load()['samples']),{'place'})
        saved=list((self.pp.directory/'history').glob('taught_*.json'));self.assertEqual(len(saved),1)
        self.assertEqual(set(json.loads(saved[0].read_text(encoding="utf-8"))['samples']),{'pick','place'})
    def test_preview_never_moves_and_exact_low_pose(self):
        self.teach_both()
        with patch('robot_controller.pick_place.motion.state',return_value=(np.array([0,-.4,.692,0,-np.pi,0]),HOME,HOME*0)), patch('robot_controller.pick_place.ProxyModel',ClearModel):
            d=self.pp.preview('E4','E5',True)
        self.assertEqual(d['stage'],'preview_ready');self.assertEqual(d['transit_z_add_mm'],50);self.assertFalse(d['motion_authorized']);self.assertFalse(self.ctl.moves);self.grip.move.assert_not_called()
        self.assertAlmostEqual(next(x for x in d['planned_route'] if x['name']=='lower_pick')['target_m_rad'][2],.012)
        self.assertEqual(d['sequence'][-1]['action'],'camera_verify')
        self.assertEqual(d['registration_id'],'abc');self.assertFalse(d['held_center_hypothesis']['validated'])
        self.assertAlmostEqual(d['transit_tcp_z_mm'],55.75)
        self.assertAlmostEqual(d['legacy_proxy_plane_mm'],16.75)
        from robot_controller.cycle_preview import audit
        self.assertFalse(audit(d,self.pp.load())['motion_authorized'])
    def test_alternate_transfer_is_preview_only(self):
        from robot_controller.adaptive_motion import NativePlanner, RouteRejected
        self.teach_both();original=NativePlanner.linear
        def reject_transfer(pl,name,p):
            if name=='transfer_with_piece':raise RouteRejected('transfer_with_piece: shoulder/tool')
            return original(pl,name,p)
        with patch('robot_controller.pick_place.motion.state',return_value=(np.array([0,-.4,.692,0,-np.pi,0]),HOME,HOME*0)), patch('robot_controller.pick_place.ProxyModel',ClearModel), patch.object(NativePlanner,'linear',reject_transfer):
            d=self.pp.preview('E4','E5',True)
        self.assertEqual(d['stage'],'preview_ready');self.assertTrue(d['alternate_transfer_preview']);self.assertFalse(d['motion_authorized']);self.assertFalse(self.ctl.moves)
        leg=next(x for x in d['planned_route'] if x['name']=='transfer_with_piece')
        self.assertEqual(leg['type'],'PREVIEW_J_PATH');self.assertFalse(leg['motion_authorized']);self.assertIn('precision_geometry',leg)
        self.assertAlmostEqual(next(x for x in d['planned_route'] if x['name']=='lower_place')['target_m_rad'][2],.012)
        self.grip.move.assert_not_called()
    def test_missing_survey_native_query_only(self):
        from robot_controller.adaptive_motion import RouteRejected
        self.teach_both()
        self.board.planning_context.side_effect=RouteRejected('No matching survey')
        self.reg.board_settings.return_value={'contact_z_mm':6.75,'piece_height_mm':10}
        with patch('robot_controller.pick_place.motion.state',return_value=(np.array([0,-.4,.692,0,-np.pi,0]),HOME,HOME*0)), patch('robot_controller.pick_place.ProxyModel',ClearModel):
            d=self.pp.preview('E4','E5',True)
        self.assertEqual(d['stage'],'preview_ready')
        self.assertIsNone(d['survey_source'])
        self.assertFalse(d['motion_authorized']); self.assertFalse(self.ctl.moves)
        self.grip.move.assert_not_called()

    def test_hardware_session_blocks_preview(self):
        self.grip.blocks_arm.return_value=True
        with self.assertRaises(ValueError):self.pp.preview('E4','E5',True)
        self.hover.control.assert_not_called()
    def test_missing_sample_no_preview(self):
        with self.assertRaises(ValueError):self.pp.preview('E4','E5',True)
        self.hover.control.assert_not_called()
