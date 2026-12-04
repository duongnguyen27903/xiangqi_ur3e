import unittest
from unittest.mock import patch
import numpy as np
from robot_controller import test_a0_motion as m

class FakeControl:
    def __init__(self,blocked=lambda p:False): self.blocked=blocked; self.moves=[]; self.stops=0
    def isPoseWithinSafetyLimits(self,p): return not self.blocked(p)
    def getInverseKinematicsHasSolution(self,p,q): return True
    def getInverseKinematics(self,p,q): return [p[0],p[1],p[2],0,0,0]
    def isJointsWithinSafetyLimits(self,q): return True
    def moveL(self,p,*args): self.moves.append(p); return True
    def isConnected(self): return True
    def isProgramRunning(self): return True
    def isSteady(self): return True
    def stopL(self,*args): self.stops+=1

class Tests(unittest.TestCase):
    def setUp(self):
        self.start=np.array([0.,-.2,.15,0.,-3.14,0.]); self.target=self.start.copy(); self.target[0]=.2
        self.q=np.r_[self.start[:3],0,0,0]; self.bounds=(np.array([-.3,-.5,.06]),np.array([.3,.1,.4]),.1)
        self.home={'pose':[0.,0.,.15,0.,-3.14,0.], 'q':[0,0,.15,0,0,0]}
    def test_offset(self):
        p=m.target_for([.194,-.486,.0084,0,-3.14,0],100)
        self.assertAlmostEqual(p[2],.1084); self.assertAlmostEqual(p[0],.194)
        with self.assertRaises(ValueError): m.target_for(p,0)
    def test_direct(self):
        c=FakeControl(); self.assertEqual([n for n,_ in m.plan(c,self.start,self.q,self.target,self.bounds)],['A0_HOVER']); self.assertEqual(c.moves,[])
    def test_fallback(self):
        c=FakeControl(lambda p:.08<p[0]<.12 and p[1]<-.15)
        self.assertEqual([n for n,_ in m.plan(c,self.start,self.q,self.target,self.bounds,self.home)],['HOME','A0_HOVER']); self.assertEqual(c.moves,[])
    def test_no_home(self):
        c=FakeControl(lambda p:True)
        with self.assertRaises(m.PlanRejected): m.plan(c,self.start,self.q,self.target,self.bounds)
        self.assertFalse(c.moves)
    def test_target_unreachable_even_home(self):
        c=FakeControl(lambda p:p[0]>.19)
        with self.assertRaises(m.PlanRejected): m.plan(c,self.start,self.q,self.target,self.bounds,self.home)
        self.assertFalse(c.moves)
    def test_below_floor(self):
        start=self.start.copy(); start[2]=.02
        with self.assertRaises(m.PlanRejected): m.plan(FakeControl(),start,self.q,self.target,self.bounds,self.home)
    def test_no_recovery_on_runtime_fault(self):
        c=FakeControl(); route=[('HOME',np.array(self.home['pose'])),('A0_HOVER',self.target)]
        with patch.object(m,'state',side_effect=[(self.start,self.q,np.zeros(6)),RuntimeError('protective stop')]):
            with self.assertRaises(RuntimeError): m.execute(c,None,self.start,self.q,route,self.bounds,lambda:None)
        self.assertEqual(len(c.moves),1);self.assertEqual(c.stops,1)
    def test_arrival(self):
        c=FakeControl(); q2=np.r_[self.target[:3],0,0,0]
        with patch.object(m,'state',side_effect=[(self.start,self.q,np.zeros(6))]+[(self.target,q2,np.zeros(6))]*3),patch.object(m.time,'sleep'):
            actual=m.execute(c,None,self.start,self.q,[('A0_HOVER',self.target)],self.bounds,lambda:None)
        np.testing.assert_allclose(actual,self.target);self.assertEqual(len(c.moves),1)
    def test_bad_bounds(self):
        with self.assertRaises(ValueError): m.checked_bounds({'workspace_min_base_m':None,'workspace_max_base_m':None,'min_safe_tcp_z_m':None},{},100)
    def test_rotate_90_degrees_and_translate(self):
        target=self.target.copy(); target[3:]=[0.,-np.pi/2,0.]
        c=FakeControl(); route=m.plan(c,self.start,self.q,target,self.bounds)
        np.testing.assert_allclose(route[0][1],target)
        self.assertEqual(c.moves,[])
    def test_full_half_turn_is_sampled(self):
        start=self.start.copy(); start[3:]=0
        target=self.target.copy(); target[3:]=[np.pi,0,0]
        samples=[]; c=FakeControl(lambda p: samples.append(p) or False)
        m.segment(c,start,target,self.q,self.bounds)
        self.assertGreaterEqual(len(samples),158)
        self.assertLess(m.angle(samples[-1],target),1e-6)
    def test_intermediate_rotation_limits_still_checked(self):
        start=self.start.copy(); start[3:]=0
        target=self.target.copy(); target[3:]=[np.pi,0,0]
        c=FakeControl(lambda p: 1.4<abs(p[3])<1.7)
        with self.assertRaises(m.PlanRejected): m.segment(c,start,target,self.q,self.bounds)
        self.assertEqual(c.moves,[])
    def test_orientation_pi(self):
        a=[0,0,0,0,np.pi,0];b=[0,0,0,0,-np.pi,0];self.assertLess(m.angle(a,b),1e-6)
if __name__=='__main__': unittest.main()
