import tempfile, shutil, unittest, json
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import cv2
from vision.fixed_camera import FixedCamera, CELLS, CORNERS
from vision.base_registration import BaseRegistration
from vision.yolo_detector import PieceDetection
from robot_controller.registration_hover import RegistrationHover
from robot_controller.board_test import BoardTest, motion, cycle
from test_a0_commissioning import FakeControl
ROOT=Path(__file__).resolve().parents[1]

class BoardTestCases(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        (self.root/'config').mkdir()
        for n in ['pendant_corners_20261203.json','ur3e_real.yaml','board_test.yaml']:shutil.copy(ROOT/'config'/n,self.root/'config')
        f=FixedCamera(self.root/'calibration_v7/board_session.json');f.observe(np.zeros((720,640,3),np.uint8),[[100,100],[500,100],[100,550],[500,550]],[.1]*4);f.freeze(True);f.data['profile_id']='p';f.save()
        self.reg=BaseRegistration(self.root,f,'p');self.reg.bind('P1',True)
        self.hover=RegistrationHover(self.reg);self.test=BoardTest(self.reg,self.hover)
        self.ctl=FakeControl();self.ctl.getTCPOffset=lambda:[0,0,.175,0,0,0]
        @contextmanager
        def connection(ip):yield self.ctl
        self.hover.receive=connection;self.hover.control=connection
        self.start=np.array([.25,-.3,.4,.01,-3.143,.001]);self.q=np.zeros(6)
    def test_all_90_targets(self):
        d=self.reg.load(); self.assertEqual(len(d['cells']),90); self.assertEqual(d['piece_height_mm'],10)
        corners=np.array(list(d['corrected_corners_xyz_mm'].values()));self.assertAlmostEqual(float((corners[1]-corners[0])@(corners[2]-corners[0])),0,places=8)
        for cell in CELLS:
            t,_=self.test.target(cell,100);self.assertAlmostEqual(t[2],.10675);self.assertAlmostEqual(self.reg.cell(cell)['reference_xyz_mm'][2],6.75)
    def simulate(self, start=None, q=None, fault=None, blocked=None):
        # Synthetic kinematics for command sequencing, not robot reachability.
        start=self.start.copy() if start is None else np.array(start,float)
        q=self.q.copy() if q is None else np.array(q,float)
        home_q=self.test.home_q();home_pose=np.array([0,-.399,.692,0,2.226,-2.214])
        data={'p':start,'q':q,'calls':[],'stops':[]}
        self.ctl.isPoseWithinSafetyLimits=lambda p:not (blocked and blocked(p))
        self.ctl.getInverseKinematics=lambda p,q:list(p)
        def move(kind,target,*args):
            data['calls'].append((kind,list(target),args))
            if fault==len(data['calls']): raise RuntimeError('protective stop')
            data['q']=np.array(target)
            data['p']=home_pose.copy() if kind=='J' and np.allclose(target,home_q) else np.array(target)
            return True
        self.ctl.moveJ=lambda *a:move('J',*a);self.ctl.moveL=lambda *a:move('L',*a)
        self.ctl.stopJ=lambda *a:data['stops'].append('J');self.ctl.stopL=lambda *a:data['stops'].append('L')
        self.addCleanup(patch.stopall)
        patch.object(motion,'state',side_effect=lambda *a:(data['p'].copy(),data['q'].copy(),np.zeros(6))).start()
        patch.object(cycle.time,'sleep').start();patch.object(motion,'dashboard',return_value='STOPPED').start()
        return data

    def test_movement(self):
        data=self.simulate()
        for cell in ('E4','B7','I1','J8'):
            target,_=self.test.target(cell,100);d=self.test.run(cell,100,.1,True)
            self.assertTrue(d['reached'],d);np.testing.assert_allclose(d['actual_m_rad'],target);self.test.verify(cell)
        self.assertEqual(self.test.progress()['verified_count'],4)
    def test_failure_no_home_retry(self):
        data=self.simulate(fault=2)
        d=self.test.run('E4',20,.1,True,destination='E5');self.assertFalse(d['reached']);self.assertIn('protective stop',d['error'])
        self.assertEqual(len(data['calls']),2);self.assertEqual(data['stops'],['L'])
        with self.assertRaises(ValueError):self.test.verify('E4')
    def test_home_default_or_legacy_null(self):
        path=self.root/'config/board_test.yaml';path.write_text('home_q_deg: null\n', encoding="utf-8")
        np.testing.assert_allclose(self.test.home_q(),np.deg2rad(cycle.HOME_DEG))
    def test_home_native_joints(self):
        path=self.root/'config/board_test.yaml';path.write_text('contact_z_mm: 6.75\npiece_height_mm: 10\nhome_q_deg: [0,-90,90,-90,-90,0]\n', encoding="utf-8")
        q=self.test.home_q();data=self.simulate();d=self.test.run('E4',100,.1,True,home=True)
        self.assertTrue(d['reached'],d);np.testing.assert_allclose(data['calls'][0][1],q);self.assertEqual(len(data['calls']),1)
    def test_progress_not_reused_after_z_change(self):
        self.simulate();self.test.run('E4',100,.1,True);self.test.verify('E4');path=self.root/'config/board_test.yaml';path.write_text('contact_z_mm: 6\npiece_height_mm: 10\n', encoding="utf-8")
        self.assertEqual(self.test.progress()['verified_count'],0)
    def test_home_to_e8_uses_joint_not_cartesian(self):
        data=self.simulate(start=[0,-.399,.692,0,2.226,-2.214],q=self.test.home_q(),blocked=lambda p:p[2]>.12)
        d=self.test.run('E8',20,.1,True);self.assertTrue(d['reached'],d)
        self.assertEqual([x[0] for x in data['calls']],['J','L'])
        self.assertAlmostEqual(data['calls'][0][1][2],.10675)
        self.assertAlmostEqual(data['calls'][1][1][2],.02675)
    def test_board_low_to_low_lift_transfer_lower(self):
        start,_=self.test.target('H3',20);data=self.simulate(start=start)
        d=self.test.run('E8',20,.1,True);self.assertTrue(d['reached'],d)
        self.assertEqual([x[0] for x in data['calls']],['L','L','L'])
        self.assertAlmostEqual(data['calls'][0][1][2],.10675);self.assertAlmostEqual(data['calls'][1][1][2],.10675)
    def test_full_cycle_home(self):
        data=self.simulate(start=[0,-.399,.692,0,2.226,-2.214],q=self.test.home_q())
        d=self.test.run('H3',20,.1,True,destination='E8');self.assertTrue(d['reached'],d);self.assertTrue(d['home_reached']);self.assertFalse(d['gripper_actuated'])
        self.assertEqual([x[0] for x in data['calls']],['J','L','L','L','L','L','J'])
        np.testing.assert_allclose(data['calls'][-1][1],self.test.home_q())
        self.assertEqual(data['calls'][0][2][0],.15);self.assertEqual(data['calls'][1][2][0],.1)
    def test_unreachable_destination_aborts_before_first_move(self):
        p,_=self.test.target('E8',20)
        data=self.simulate(start=[0,-.399,.692,0,2.226,-2.214],q=self.test.home_q(),blocked=lambda x:np.linalg.norm(np.array(x)[:2]-p[:2])<.002)
        d=self.test.run('H3',20,.1,True,destination='E8');self.assertFalse(d['reached']);self.assertFalse(data['calls']);self.assertIn('sample',d['error'])
    def test_no_confirmation_no_motion(self):
        data=self.simulate();d=self.test.run('E8',20,.1,False);self.assertFalse(d['reached']);self.assertEqual(data['calls'],[])
    def test_home_already_no_motion(self):
        data=self.simulate(start=[0,-.399,.692,0,2.226,-2.214],q=self.test.home_q());d=self.test.run('E8',20,.1,True,home=True)
        self.assertTrue(d['home_reached'],d);self.assertFalse(data['calls'])
    def test_height_projection_with_intrinsics(self):
        d=self.reg.load();xyz=np.array([d['corrected_corners_xyz_mm'][c] for c in CORNERS]);xyz[:,2]=0
        K=np.array([[900.,0,320],[0,900,360],[0,0,1]])
        rvec=np.array([np.pi,0.,0.]); tvec=np.array([0.,-318.,850.])
        uv=cv2.projectPoints(xyz,rvec,tvec,K,None)[0].reshape(4,2)
        f=self.reg.fixed;f.observe(np.zeros((720,640,3),np.uint8),uv,[.1]*4);f.freeze(True);f.data['profile_id']='p';f.save();self.reg.bind('P1',True)
        ref=np.array(self.reg.cell('E4')['reference_xyz_mm']);ref[2]=10
        x,y=cv2.projectPoints(ref.reshape(1,3),rvec,tvec,K,None)[0].ravel()
        det=PieceDetection('red_cannon',.9,(x-8,y-8,x+8,y+8))
        p=self.reg.piece_preview([det],'E4','E5',{'camera_matrix':K.tolist(),'image_wh':[640,720]})
        self.assertEqual(p['mapping_mode'],'calibrated_piece_height');self.assertLess(p['source']['offset_xy_mm'],.001);self.assertAlmostEqual(p['source']['nominal_piece_top_xyz_mm'][2],16.75)
