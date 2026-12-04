import json
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from contextlib import nullcontext
from unittest.mock import Mock, patch
import numpy as np
from robot_controller.hardware_cycle import HardwareCycle
from robot_controller.motion_cycle import Leg
from robot_controller.cycle_preview import LEG_NAMES
from robot_controller.grasp_verification import simulated_feedback

ROOT = Path(__file__).resolve().parents[1]

class HardwareCycleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.pp = Mock(directory=Path(temp.name))
        self.data = json.loads((ROOT/'tests/fixtures/v727/taught.json').read_text(encoding="utf-8"))
        self.key = {k:self.data[k] for k in ('registration_id','robot_ip','expected_tcp_offset_m_rad')}
        self.pp.context.return_value = ({}, self.key)
        self.pp.load.return_value = self.data
        self.home = np.array([0,-np.pi/2,0,-np.pi/2,0,0])
        self.pp.board.home_q.return_value = self.home
        self.pick = np.array(self.data['samples']['pick']['tcp_m_rad']); self.place = np.array(self.data['samples']['place']['tcp_m_rad']); self.place[1] -= .042
        self.pp.targets.return_value = (self.pick,self.place)
        self.route = Mock(); self.route.verify.return_value = True
        a=self.pick.copy(); a[2]+=.1; b=self.place.copy();b[2]+=.1
        self.route.legs = [Leg(n,k,p,self.home.copy()) for n,k,p in zip(LEG_NAMES,('J','L','L','L','L','L','J'),(a,self.pick,a,b,self.place,b,None))]
        self.auth=Mock(); self.auth.prepare.return_value=self.route
        self.pp.grip.lock=RLock();self.pp.grip.config=tuple(self.data['device']['connection']); self.pp.grip.uncertain=False
        self.info=simulated_feedback(self.data,'place','normal')
        self.pp.grip.inspect.side_effect=lambda:self.info
        self.moves=[]
        def grip_move(target,**kw):
            self.moves.append(('grip',target)); self.info=simulated_feedback(self.data,'pick' if target==self.data['device']['close_mm'] else 'place','normal');return self.info
        self.pp.grip.move.side_effect=grip_move
        self.pp.hover.receive.side_effect=lambda ip:nullcontext(Mock())
        self.pp.hover.control.side_effect=lambda ip:nullcontext(Mock())
        self.controller=HardwareCycle(self.pp,RLock(),self.auth)
        patcher=patch('robot_controller.hardware_cycle.arm.state',return_value=(self.pick,self.home,np.zeros(6)));patcher.start();self.addCleanup(patcher.stop)
        def fake_execute(ctl,rr,legs,event,*args,**kwargs):
            l=legs[0]; self.moves.append(('arm',l.name)); kwargs['pre_leg'](self.pick,self.home,l); event['motion_command_attempted']=True; kwargs['post_leg'](self.pick,self.home,l);return self.pick,self.home
        patcher=patch('robot_controller.hardware_cycle.motion.execute',side_effect=fake_execute);self.execute=patcher.start();self.addCleanup(patcher.stop)
    def run_cycle(self):return self.controller.run('E4','E5',confirmed=True)
    def test_no_authority_no_writes(self):
        self.controller.authority=None
        r=self.run_cycle();self.assertEqual(r['status'],'blocked');self.assertFalse(self.moves);self.pp.grip.inspect.assert_not_called()
    def test_order_and_saved_report(self):
        r=self.run_cycle();self.assertTrue(r['completed'],r);self.assertTrue(r['home_reached']);self.assertEqual(self.moves,[('grip',40),('arm','approach_source'),('arm','lower_pick'),('grip',33),('arm','lift_with_piece'),('arm','transfer_with_piece'),('arm','lower_place'),('grip',40),('arm','lift_empty'),('arm','home_J')]);self.assertEqual(self.execute.call_count,7)
        self.assertEqual(json.loads((self.pp.directory/'hardware_cycles'/(r['cycle_id']+'.json')).read_text(encoding="utf-8")),r)
    def test_miss_stops_without_lift_or_home(self):
        original=self.pp.grip.move.side_effect
        def miss(target,**kw):
            result=original(target,**kw)
            if target==33:self.info=simulated_feedback(self.data,'pick','miss');return self.info
            return result
        self.pp.grip.move.side_effect=miss
        r=self.run_cycle();self.assertEqual(r['status'],'stopped');self.assertIn('miss_candidate',r['error']);self.assertEqual(self.execute.call_count,2);self.assertEqual(self.moves[-1],('grip',33))
    def test_independent_confirmation_required(self):
        self.route.verify.side_effect=lambda phase,info:phase!='close_pick'
        r=self.run_cycle();self.assertEqual(r['status'],'stopped');self.assertEqual(self.execute.call_count,2)
    def test_preview_dict_not_accepted(self):
        self.auth.prepare.return_value={'stage':'preview_ready','dry_run':True}
        r=self.run_cycle();self.assertEqual(r['status'],'blocked');self.assertFalse(self.moves)
    def test_taught_pose_mismatch_no_writes(self):
        self.route.legs[1].pose=self.pick+np.array([0,0,.001,0,0,0]);r=self.run_cycle();self.assertEqual(r['status'],'blocked');self.assertFalse(self.moves)
    def test_release_failure_no_home(self):
        original=self.pp.grip.move.side_effect
        def failure(target,**kw):
            result=original(target,**kw)
            if target==40 and self.execute.call_count==5:self.info=simulated_feedback(self.data,'place','release_failed');return self.info
            return result
        self.pp.grip.move.side_effect=failure
        r=self.run_cycle();self.assertEqual(r['status'],'stopped');self.assertEqual(self.execute.call_count,5);self.assertFalse(r['home_reached'])
    def test_arm_fault_no_retry(self):
        self.execute.side_effect=RuntimeError('fault');r=self.run_cycle();self.assertEqual(r['status'],'stopped');self.assertEqual(self.execute.call_count,1);self.assertEqual(self.moves,[('grip',40)])
    def test_no_confirmation_or_publishing(self):
        for ok,pub in [(False,False),(True,True)]:
            r=self.controller.run('E4','E5',confirmed=ok,publishing=pub);self.assertEqual(r['status'],'blocked')
        self.assertFalse(self.moves)
