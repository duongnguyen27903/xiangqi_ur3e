import unittest, tempfile, shutil, json, csv
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from vision.fixed_camera import FixedCamera
from vision.base_registration import BaseRegistration
from robot_controller.registration_hover import RegistrationHover
from robot_controller.board_test import BoardTest
from robot_controller.reachability import ReachabilitySurvey, probe, HEIGHTS, motion
from test_a0_commissioning import FakeControl

class SurveyTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); root=Path(tmp.name)
        (root/'config').mkdir(); src=Path(__file__).resolve().parents[1]/'config'
        for n in ['pendant_corners_20261203.json','ur3e_real.yaml','board_test.yaml']:shutil.copy(src/n,root/'config')
        f=FixedCamera(root/'calibration_v7/board_session.json');f.observe(np.zeros((720,640,3),np.uint8),[[100,100],[500,100],[100,550],[500,550]],[.1]*4);f.freeze(True);f.data['profile_id']='p';f.save()
        self.reg=BaseRegistration(root,f,'p');self.reg.bind('P1',True)
        self.hover=RegistrationHover(self.reg); self.board=BoardTest(self.reg,self.hover)
        self.survey=ReachabilitySurvey(self.reg,self.hover,self.board)
        self.ctl=FakeControl();self.ctl.getTCPOffset=lambda:[0,0,.175,0,0,0]
        self.ctl.moveJ=lambda *a:self.fail('motion not permitted in survey')
        self.ctl.moveL=lambda *a:self.fail('motion not permitted in survey')
        @contextmanager
        def conn(ip):yield self.ctl
        self.hover.receive=conn;self.hover.control=conn
        self.q=np.zeros(6);self.p=np.array([0,-.3,.4,0,-3.14,0])
        self.state=patch.object(motion,'state',return_value=(self.p,self.q,np.zeros(6)));self.state.start();self.addCleanup(self.state.stop)
        self.dash=patch.object(motion,'dashboard',return_value='NORMAL');self.dash.start();self.addCleanup(self.dash.stop)
    def test_all_540_no_motion(self):
        d=self.survey.run(); self.assertTrue(d['complete'],d.get('error')); self.assertEqual(d['checked_count'],540)
        self.assertEqual(len({(r['cell'],r['z_add_mm']) for r in d['rows']}),540)
        self.assertTrue(all(r['status']=='candidate' and r['collision_status']=='unknown' and not r['motion_authorized'] for r in d['rows']))
        for row in d['rows']:self.assertAlmostEqual(row['pose_m_rad'][2],(6.75+row['z_add_mm'])/1000)
        self.assertFalse(d['motion_command_attempted']); self.assertEqual(self.survey.load()['checked_count'],540)
        with self.survey.csv_path.open(encoding='utf-8-sig') as f: self.assertEqual(len(list(csv.DictReader(f))),540)
        self.assertEqual(len(self.survey.render(d,100,'E8')[1]['heights']),6)
    def test_classify(self):
        p=[0,0,.1,0,0,0]; seeds=[('actual',np.zeros(6))]
        self.ctl.isPoseWithinSafetyLimits=lambda p:False
        self.assertEqual(probe(self.ctl,p,seeds)['status'],'pose_limit')
        self.ctl.getInverseKinematicsHasSolution=lambda p,q:False
        self.assertEqual(probe(self.ctl,p,seeds)['status'],'no_ik')
        self.ctl.isPoseWithinSafetyLimits=lambda p:True;self.ctl.getInverseKinematicsHasSolution=lambda p,q:True
        self.ctl.isJointsWithinSafetyLimits=lambda q:False
        self.assertEqual(probe(self.ctl,p,seeds)['status'],'joint_limit')
    def test_second_seed(self):
        self.ctl.getInverseKinematicsHasSolution=lambda p,q:q[0]>0
        d=probe(self.ctl,[0,0,.1,0,0,0],[('actual',np.zeros(6)),('alternate',np.ones(6))]);self.assertEqual(d['status'],'candidate');self.assertEqual(len(d['attempts']),2)
    def test_partial_connection_error(self):
        n=[0]
        def check(p):
            n[0]+=1
            if n[0]==4:raise RuntimeError('connection lost')
            return True
        self.ctl.isPoseWithinSafetyLimits=check
        d=self.survey.run();self.assertFalse(d['complete']);self.assertEqual(d['checked_count'],3);self.assertEqual(d['rows'][3]['status'],'not_checked');self.assertIn('connection lost',d['error'])
    def test_observation_not_approval_and_stale(self):
        d=self.survey.run(); self.survey.mark('E8','<body> contact')
        table,detail=self.survey.render(d,20,'E8'); self.assertIn('&lt;body&gt;',table);self.assertEqual(detail['collision_status'],'reported_hazard');self.assertFalse(detail['motion_authorized'])
        self.reg.bind('P2',True)
        with self.assertRaises(ValueError):self.survey.load()
        self.assertEqual(self.survey.observations()['items'],{})
    def test_corner_revision_requires_new_survey(self):
        from robot_controller.adaptive_motion import survey_for, RouteRejected
        current=self.reg.dataset()
        old=dict(current,poses={
            'P1':[194.66,-486.14,8.40,.010,-3.143,.001],
            'P2':[-188.14,-486.83,10.44,.010,-3.142,.014],
            'P3':[-188.13,-149.68,6.64,.010,-3.142,.014],
            'P4':[192.94,-148.18,6.07,.018,3.158,-.019]})
        self.reg.dataset_path.write_text(json.dumps(old),encoding='utf-8')
        self.reg.bind('P1',True)
        previous=self.survey.run();self.assertTrue(previous['complete'])
        self.reg.dataset_path.write_text(json.dumps(current),encoding='utf-8')
        with self.assertRaises(ValueError):self.reg.load()
        revised,_=self.reg.bind('P1',True)
        self.assertNotEqual(previous['registration_id'],revised['registration_id'])
        with self.assertRaises(ValueError):self.survey.load()
        cells={r['cell']:r['reference_tcp_pose_m_rad'] for r in revised['cells']}
        with self.assertRaises(RouteRejected):
            survey_for(self.reg.root,revised['registration_id'],[0,0,.175,0,0,0],previous['robot_ip'],cells)
        self.assertTrue(self.survey.run()['complete'])
        self.assertEqual(self.survey.load()['registration_id'],revised['registration_id'])

    def test_changed_robot_position(self):
        n=[0]
        def state(*args):
            n[0]+=1;return self.p,self.q+(0.1 if n[0]>3 else 0),np.zeros(6)
        with patch.object(motion,'state',side_effect=state):d=self.survey.run()
        self.assertFalse(d['complete']);self.assertIn('position changed',d['error']);self.assertEqual(d['checked_count'],2)
if __name__=='__main__':unittest.main()
