import copy,json,unittest
from pathlib import Path
import numpy as np
from robot_controller.cycle_preview import begin,advance,audit,digest
from robot_controller.grasp_verification import classify,simulated_feedback
from robot_controller.precision_model import supported_piece_center_hypothesis,PrecisionModel,Piece

FIX=Path(__file__).parent/'fixtures/v727'
class CycleTests(unittest.TestCase):
    def setUp(self):
        self.t=json.loads((FIX/'taught.json').read_text(encoding="utf-8"));self.p=json.loads((FIX/'last_preview.json').read_text(encoding="utf-8"))
        # Old user log predates binding fields; bind only in regression fixture.
        self.p.update(registration_id=self.t['registration_id'],taught_digest=digest(self.t))
    def run_scenario(self,name):
        s=begin(self.p,self.t,name)
        while s['status']=='running':s=advance(s,self.p,self.t)
        self.assertFalse(s['motion_authorized']);self.assertFalse(s['motion_command_attempted']);self.assertFalse(s['gripper_actuated'])
        return s
    def test_actual_fixture_audit(self):
        a=audit(self.p,self.t);self.assertEqual(sum(x['samples'] for x in a['legs']),287)
        self.assertEqual(sum(x['review_required'] for x in a['legs']),4);self.assertFalse(a['motion_authorized'])
    def test_normal(self):
        s=self.run_scenario('normal');self.assertEqual(s['status'],'simulation_complete');self.assertEqual(s['index'],13)
        self.assertFalse(s['history'][4]['evidence']['grasp_verified']);self.assertFalse(s['history'][9]['evidence']['release_verified'])
    def test_miss_stops_before_lift(self):
        s=self.run_scenario('miss');self.assertEqual(s['index'],5);self.assertEqual(s['status'],'stopped');self.assertEqual(s['history'][-1]['evidence']['classification'],'miss_candidate')
    def test_ambiguous_and_fault_stop(self):
        for scenario in ('ambiguous','fault'):
            s=self.run_scenario(scenario);self.assertEqual(s['index'],5);self.assertEqual(s['history'][-1]['evidence']['classification'],'unknown')
    def test_release_failure_stops(self):
        s=self.run_scenario('release_failed');self.assertEqual(s['index'],10);self.assertEqual(s['status'],'stopped')
    def test_camera_mismatch(self):
        s=self.run_scenario('camera_failed');self.assertEqual(s['index'],13);self.assertEqual(s['status'],'stopped')
    def test_profile_change(self):
        s=begin(self.p,self.t,'normal'); self.t['device']['close_mm']=34
        with self.assertRaises(ValueError):advance(s,self.p,self.t)
        with self.assertRaises(ValueError):begin(self.p,self.t,'normal')
    def test_old_unbound_plan_rejected(self):
        del self.p['taught_digest']
        with self.assertRaises(ValueError):begin(self.p,self.t,'normal')
    def test_wrong_sequence_and_authorized_flag_rejected(self):
        self.p['sequence'][3]['mm']=1
        with self.assertRaises(ValueError):begin(self.p,self.t,'normal')
        self.p['motion_authorized']=True
        with self.assertRaises(ValueError):begin(self.p,self.t,'normal')
    def test_readonly_classifier(self):
        info=simulated_feedback(self.t,'pick','normal');self.assertEqual(classify(self.t,info,'pick')['classification'],'grasp_candidate')
        for key,val in [('target_mm',34),('force_percent',80)]:
            broken=copy.deepcopy(info);broken['motion'][key]=val
            self.assertEqual(classify(self.t,broken,'pick')['classification'],'unknown')
        info['status']['moving']=True;self.assertEqual(classify(self.t,info,'pick')['classification'],'unknown')
    def test_offset_hypothesis_actual_data(self):
        p=self.p['pick_pose_m_rad'];hyp=supported_piece_center_hypothesis(p,.00675,.01,p[:2]);self.assertAlmostEqual(np.linalg.norm(hyp),.01175-p[2],places=8)
        leg=self.p['planned_route'][2];m=PrecisionModel(.00675,.01,opening_mm=35);piece=Piece('E4',tuple(p[:2]),.016,.01)
        old=m.diagnose(leg['sampled_q_rad'],held=piece);new=m.diagnose(leg['sampled_q_rad'],held=piece,held_center_local=hyp)
        self.assertAlmostEqual(old['estimated_gap_mm'],-5.821,delta=.05);self.assertGreater(new['estimated_gap_mm'],old['estimated_gap_mm']);self.assertFalse(new['motion_authorized'])
