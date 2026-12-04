"""Shared, supervised UR3e transit planner. Native limits != collision detection.
No automatic recovery or gripper actuation. All stages screened before execution.
"""
from dataclasses import dataclass
import math
import time
import numpy as np
from robot_controller import test_a0_motion as motion

HOME_DEG = [0, -90, 0, -90, 0, 0]  # observed in user's Home RTDE log

@dataclass
class Leg:
    name: str
    kind: str
    pose: object
    q: np.ndarray

    def data(self):
        return {'name':self.name,'type':self.kind,'target_m_rad':None if self.pose is None else self.pose.tolist(),'target_q_rad':self.q.tolist()}


def at_home(q, home):
    return bool(np.max(np.abs(motion.vec(q)-motion.vec(home))) <= .01)


def joint_limits(ctl, start_q, end_q):
    # Sample joint interpolation for native safety limits, not swept geometry.
    n=max(1,math.ceil(float(np.max(np.abs(end_q-start_q)))/.10))
    for i in range(1,n+1):
        sample=start_q+(end_q-start_q)*i/n
        if not ctl.isJointsWithinSafetyLimits(sample.tolist()):
            raise ValueError(f'Controller joint limits: sample {i}/{n}, q={sample.tolist()}')


def ik(ctl, p, q):
    if not ctl.getInverseKinematicsHasSolution(p.tolist(),q.tolist()):
        raise ValueError(f'No IK solution at pose {p.tolist()}')
    if not ctl.isPoseWithinSafetyLimits(p.tolist()):
        raise ValueError(f'Pose outside native safety limits: {p.tolist()}')
    out=motion.vec(ctl.getInverseKinematics(p.tolist(),q.tolist()))
    if not ctl.isJointsWithinSafetyLimits(out.tolist()):
        raise ValueError(f'IK joint solution outside native limits: {out.tolist()}')
    return out


def linear_screen(ctl, start, end, q):
    # Same SO(3) interpolation as old screening, but record the failing sample.
    R0=motion.cv2.Rodrigues(start[3:])[0]; R1=motion.cv2.Rodrigues(end[3:])[0]
    w=motion.cv2.Rodrigues(R0.T@R1)[0].reshape(3)
    steps=max(1,math.ceil(np.linalg.norm(end[:3]-start[:3])/.01),math.ceil(np.linalg.norm(w)/.02))
    for i in range(1,steps+1):
        t=i/steps
        p=np.r_[start[:3]+t*(end[:3]-start[:3]),motion.cv2.Rodrigues(R0@motion.cv2.Rodrigues(w*t)[0])[0].reshape(3)]
        try: q=ik(ctl,p,q)
        except Exception as e: raise ValueError(f'Cartesian sample {i}/{steps}: {e}') from e
    return q


class Planner:
    def __init__(self,ctl,pos,q,home,transit_z,log):
        self.ctl=ctl; self.pos=motion.vec(pos).copy(); self.q=motion.vec(q).copy()
        self.home=motion.vec(home); self.transit_z=float(transit_z); self.log=log; self.legs=[]

    def _stage(self,name): self.log['stage']='plan_'+name

    def linear(self,name,p):
        p=motion.vec(p).copy()
        if np.linalg.norm(p[:3]-self.pos[:3])<1e-7 and motion.angle(p,self.pos)<1e-7: return
        self._stage(name)
        q=linear_screen(self.ctl,self.pos,p,self.q)
        self.legs.append(Leg(name,'L',p,q));self.pos=p;self.q=q

    def joint_pose(self,name,p):
        self._stage(name)
        p=motion.vec(p).copy(); q=ik(self.ctl,p,self.q)
        joint_limits(self.ctl,self.q,q)
        self.legs.append(Leg(name,'J',p,q));self.pos=p;self.q=q

    def lift(self,name,z):
        if self.pos[2]<z:
            p=self.pos.copy();p[2]=z;self.linear(name,p)

    def visit(self,name,target):
        target=motion.vec(target).copy(); height=max(self.transit_z,float(target[2]))
        approach=target.copy();approach[2]=height
        if at_home(self.q,self.home):
            # Don't impose a Cartesian line from the singular Home.
            self.joint_pose(name+'_approach_J',approach)
        else:
            # Within board work, keep a raised Cartesian transfer. If already
            # above transit, don't descend during lateral movement.
            height=max(height,float(self.pos[2]));self.lift(name+'_lift',height)
            approach[2]=height;self.linear(name+'_transfer_L',approach)
        self.linear(name+'_lower',target)

    def return_home(self):
        if at_home(self.q,self.home): return
        self.lift('home_lift',self.transit_z)
        self._stage('home_J')
        joint_limits(self.ctl,self.q,self.home)
        self.legs.append(Leg('home_J','J',None,self.home.copy()));self.q=self.home.copy()


def execute(ctl,rr,legs,log,linear_speed,check_identity=lambda:None,joint_speed=.15,joint_accel=.2,linear_accel=.03,pre_leg=None,post_leg=None):
    """Each leg waits for feedback; on any fault stop that leg and abort.
    Never send subsequent leg, including Home, after fault.
    """
    log['legs']=[]
    actual,q,_=motion.state(rr,True)
    for leg in legs:
        log['stage']='execute_'+leg.name
        check_identity()
        actual,q,_=motion.state(rr,True)
        if pre_leg is not None: pre_leg(actual,q,leg)
        # Re-screen against actual state before issuing each motion.
        if leg.kind=='J':
            joint_limits(ctl,q,leg.q)
            if leg.pose is not None: ik(ctl,leg.pose,q)
            travel=float(np.max(np.abs(q-leg.q))); speed=joint_speed;acc=joint_accel
        else:
            linear_screen(ctl,actual,leg.pose,q)
            travel=max(float(np.linalg.norm(actual[:3]-leg.pose[:3])),.25*motion.angle(actual,leg.pose));speed=linear_speed;acc=linear_accel
        deadline=time.monotonic()+max(20.,3*travel/speed+10.,6*math.sqrt(travel/acc)+10.)
        record={**leg.data(),'attempted':True,'accepted':False,'reached':False,'speed':speed,'acceleration':acc}
        log['legs'].append(record);log['motion_command_attempted']=True
        try:
            if leg.kind=='J': accepted=ctl.moveJ(leg.q.tolist(),speed,acc,True)
            else: accepted=ctl.moveL(leg.pose.tolist(),speed,acc,True)
            if not accepted: raise RuntimeError('move'+leg.kind+' rejected by controller')
            record['accepted']=True;log['motion_accepted']=True
            settled=0
            while time.monotonic()<deadline:
                if not ctl.isConnected() or not ctl.isProgramRunning(): raise RuntimeError('Control channel / program stopped')
                check_identity();actual,q,qd=motion.state(rr)
                pose_ok=leg.pose is None or motion.arrived(actual,leg.pose)
                joint_ok=leg.kind!='J' or at_home(q,leg.q)
                if pose_ok and joint_ok and np.max(np.abs(qd))<.005 and ctl.isSteady():
                    settled+=1
                    if settled>=3: break
                else: settled=0
                time.sleep(.05)
            else: raise TimeoutError('Motion did not settle at target')
            if post_leg is not None: post_leg(actual,q,leg)
            record.update(reached=True,actual_m_rad=actual.tolist(),actual_q_rad=q.tolist())
        except BaseException as e:
            record['error']=str(e)
            try:
                if leg.kind=='J': ctl.stopJ(.3)
                else: ctl.stopL(.3)
            except Exception as stop_error: record['stop_error']=str(stop_error)
            raise
    return actual,q
