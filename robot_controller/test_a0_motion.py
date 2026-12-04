"""Supervised one-shot A0 hover commissioning; never driven by game or camera.
Run as module. No power-on, unlock, gripper, automatic recovery or production arming.
"""
import argparse
import json
import math
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from vision.fixed_camera import FixedCamera, atomic_json
from vision.base_registration import BaseRegistration
import hashlib

ROOT = Path(__file__).resolve().parents[1]
SPEED = .01  # m/s, commissioning cap, not a safety-rated limit
ACCEL = .03

class PlanRejected(ValueError):
    pass


def vec(value, n=6):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError('Invalid vector / missing configuration')
    return a


def angle(a,b):
    ra = cv2.Rodrigues(np.asarray(a)[3:].astype(float))[0]
    rb = cv2.Rodrigues(np.asarray(b)[3:].astype(float))[0]
    return float(np.linalg.norm(cv2.Rodrigues(ra.T @ rb)[0]))


def registered(root):
    root = Path(root)
    cfg = yaml.safe_load((root/'config/camera1_fixed.yaml').read_text(encoding='utf-8'))
    intr = json.loads((root/cfg['intrinsics_file']).read_text(encoding='utf-8')) if cfg.get('intrinsics_file') else None
    profile = hashlib.sha256(json.dumps(intr,sort_keys=True).encode()).hexdigest()
    reg = BaseRegistration(root, FixedCamera(root/'calibration_v7/board_session.json'), profile)
    data = reg.load()  # checks lock/dataset identity, NOT live-camera visibility
    cell = next(c for c in data['cells'] if c['cell']=='A0')
    return data, vec(cell['reference_tcp_pose_m_rad'])


def target_for(reference, clearance_mm):
    if not math.isfinite(clearance_mm) or not 50 <= clearance_mm <= 150:
        raise ValueError('Hover clearance must be 50..150 mm; verify actual tool clearance')
    p = vec(reference).copy(); p[2] += clearance_mm/1000
    return p


def configuration_issues(cfg):
    """Report all missing/invalid inputs without opening robot connections."""
    fields = {'workspace_min_base_m':3, 'workspace_max_base_m':3,
              'min_safe_tcp_z_m':None, 'expected_tcp_offset_m_rad':6}
    issues = {}
    if not isinstance(cfg, dict):
        return {'config':'Expected a YAML mapping'}
    for key,n in fields.items():
        value = cfg.get(key)
        if value is None:
            issues[key] = 'Missing (null); enter verified actual value'
            continue
        try:
            if n is None:
                if isinstance(value, bool) or not math.isfinite(float(value)): raise ValueError()
            else:
                vec(value,n)
        except (ValueError, TypeError, OverflowError):
            issues[key] = 'Expected finite scalar in m' if n is None else f'Expected {n} finite numbers in m/rad' if n==6 else 'Expected [X,Y,Z] in m'
    return issues


# User-confirmed Installation > TCP: tool +Z 175 mm, other components zero.
DEFAULT_TCP = [0., 0., .175, 0., 0., 0.]


def resolve_config(cfg, data):
    """Fill legacy nulls with a narrow board-hover test envelope, not a safety rating.

    Explicit values are never silently replaced. No robot safety settings changed.
    """
    if not isinstance(cfg, dict):
        raise ValueError('Expected YAML mapping')
    poses = data.get('measured_poses_mm_rad', {})
    if set(poses) != {'P1','P2','P3','P4'}:
        raise ValueError('Four measured P poses required for automatic hover envelope')
    xyz = np.array([vec(p)[:3] for p in poses.values()]) / 1000.
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    floor = float(high[2] + .05)
    defaults = {
        'hover_z_add_mm': 100,
        'expected_tcp_offset_m_rad': DEFAULT_TCP.copy(),
        'workspace_min_base_m': [float(low[0]-.05), float(low[1]-.05), floor],
        'workspace_max_base_m': [float(high[0]+.05), float(high[1]+.05), float(high[2]+.30)],
        'min_safe_tcp_z_m': floor,
    }
    resolved = dict(cfg)
    sources = {}
    for k,v in defaults.items():
        if resolved.get(k) is None:
            resolved[k] = v
            sources[k] = 'user_confirmed_tcp' if k == 'expected_tcp_offset_m_rad' else 'board_hover_default'
        else:
            sources[k] = 'existing_config'
    return resolved, sources


def checked_bounds(cfg, data, clearance):
    issues = configuration_issues(cfg)
    if issues:
        raise ValueError('config/a0_commissioning.yaml: ' + '; '.join(f'{k}: {v}' for k,v in issues.items()))
    lo,hi = vec(cfg['workspace_min_base_m'],3),vec(cfg['workspace_max_base_m'],3)
    floor = float(cfg['min_safe_tcp_z_m'])
    if not math.isfinite(floor) or np.any(lo>=hi) or not lo[2]<=floor<hi[2]:
        raise ValueError('Invalid measured workspace / minimum safe TCP Z')
    # Never plan under highest of measured board references plus 50mm.
    highest = max(p[2]/1000 for p in data['measured_poses_mm_rad'].values())
    if floor < highest + .05 - 1e-9:
        raise ValueError(f'min_safe_tcp_z_m must be >= {highest+.05:.5f} m (measured highest reference + 50mm); verify actual clearance')
    return lo,hi,floor


def state(rr, steady=False):
    if not rr.isConnected() or int(rr.getRobotMode())!=7 or int(rr.getSafetyMode())!=1:
        raise RuntimeError('RTDE disconnected or robot/safety mode not RUNNING/NORMAL')
    t0=float(rr.getTimestamp()); time.sleep(.025); t1=float(rr.getTimestamp())
    if not math.isfinite(t0+t1) or t1<=t0:
        raise RuntimeError('RTDE data not updating')
    p,q,qd = vec(rr.getActualTCPPose()),vec(rr.getActualQ()),vec(rr.getActualQd())
    if steady and np.max(np.abs(qd))>.005:
        raise RuntimeError('Robot not stationary')
    return p,q,qd


def dashboard(ip, command):
    # Strict allowlist: query only. No play/stop/unlock/power commands.
    if command not in ('is in remote control','programState','robotmode','safetystatus'):
        raise ValueError('Dashboard query only')
    with socket.create_connection((ip,29999),timeout=3) as s:
        s.settimeout(3)
        with s.makefile('rwb') as f:
            f.readline(); f.write((command+'\n').encode()); f.flush()
            return f.readline().decode(errors='replace').strip()


def inside(p,bounds):
    lo,hi,floor=bounds
    return bool(np.all(p[:3]>=lo) and np.all(p[:3]<=hi) and p[2]>=floor)


def segment(control, start, end, q_start, bounds):
    """Screen sampled Cartesian route, not a collision checker or safety function."""
    start,end,q=vec(start),vec(end),vec(q_start)
    # interpolate orientation on SO(3), not raw rotation vectors near pi
    R0=cv2.Rodrigues(start[3:])[0]; R1=cv2.Rodrigues(end[3:])[0]
    w=cv2.Rodrigues(R0.T@R1)[0].reshape(3)
    steps=max(1,math.ceil(np.linalg.norm(end[:3]-start[:3])/.01),math.ceil(np.linalg.norm(w)/.02))
    # A full half-turn needs up to 158 orientation samples at 0.02 rad.
    # Keep the existing translation-length guard, not a cap on rotation samples.
    if bounds is not None and np.linalg.norm(end[:3]-start[:3])>1.5: raise PlanRejected('Route too long for one-shot test')
    if bounds is not None and not inside(start,bounds): raise PlanRejected('Start outside hover test envelope / below minimum height; use Pendant to reach a clear elevated pose first')
    for i in range(1,steps+1):
        t=i/steps; p=np.r_[start[:3]+t*(end[:3]-start[:3]),cv2.Rodrigues(R0@cv2.Rodrigues(w*t)[0])[0].reshape(3)]
        if bounds is not None and not inside(p,bounds): raise PlanRejected('Route outside hover test envelope')
        if not control.isPoseWithinSafetyLimits(p.tolist()) or not control.getInverseKinematicsHasSolution(p.tolist(),q.tolist()):
            raise PlanRejected('Pose outside controller limits or no IK solution')
        next_q=vec(control.getInverseKinematics(p.tolist(),q.tolist()))
        if not control.isJointsWithinSafetyLimits(next_q.tolist()) or (bounds is not None and np.max(np.abs(next_q-q))>.20):
            raise PlanRejected('Joint limits or discontinuous IK branch')
        q=next_q
    return q


def plan(control,start,q,target,bounds,home=None):
    try:
        segment(control,start,target,q,bounds)
        return [('A0_HOVER',target)]
    except PlanRejected as direct:
        if home is None: raise PlanRejected(f'Direct route rejected: {direct}; no taught Home') from direct
        # Fallback is planned completely before sending ANY move.
        hp=vec(home['pose']); hq=vec(home['q'])
        qh=segment(control,start,hp,q,bounds)
        if np.max(abs(qh-hq))>.10: raise PlanRejected('Home IK branch differs from taught Home')
        segment(control,hp,target,qh,bounds)
        return [('HOME',hp),('A0_HOVER',target)]


def arrived(p,target):
    return np.linalg.norm(p[:3]-target[:3])<=.002 and angle(p,target)<=math.radians(1)


def execute(control,rr,start,q,route,bounds,check_identity,telemetry=None,screened_q=None,speed=SPEED,accel=ACCEL):
    for name,target in route:
        check_identity()
        p,actual_q,_=state(rr,True)
        if not arrived(p,start) or np.max(abs(actual_q-q))>.05:
            raise RuntimeError('Start changed since planning; re-plan manually')
        expected_q=segment(control,p,target,actual_q,bounds) if screened_q is None else screened_q
        screened_q=None # applies only to the first segment
        # Allow time for rotation even for a nearly stationary TCP position.
        # 0.25 m/rad is a conservative timing heuristic, not a safety limit.
        travel=max(np.linalg.norm(p[:3]-target[:3]), .25*angle(p,target))
        timeout=max(15.,travel/speed*3+10., 3*(2*math.sqrt(travel/accel))+10.)
        deadline=time.monotonic()+timeout
        try:
            print('MOVING',name,target.tolist(),flush=True)
            if telemetry is not None: telemetry['motion_command_attempted']=True
            if not control.moveL(target.tolist(),speed,accel,True):
                raise RuntimeError('moveL rejected')
            if telemetry is not None: telemetry['motion_accepted']=True
            settled=0
            while time.monotonic()<deadline:
                if not control.isConnected() or not control.isProgramRunning():
                    raise RuntimeError('Control channel / program stopped')
                check_identity()
                pos,actual_q,qd=state(rr)
                if bounds is not None and not inside(pos,bounds): raise RuntimeError('TCP left hover test envelope')
                if arrived(pos,target) and np.max(abs(qd))<.005 and control.isSteady():
                    settled+=1
                    if settled>=3: break
                else: settled=0
                time.sleep(.05)
            else: raise TimeoutError('A0/Home motion timeout')
            if bounds is not None and np.max(abs(actual_q-expected_q))>.10:
                raise RuntimeError('Unexpected joint branch at destination')
            print('REACHED',name,pos.tolist(),flush=True)
            start,q=pos,actual_q
        except BaseException:
            try: control.stopL(.3)
            except Exception: print('Software stop failed: use physical safety stop immediately',flush=True)
            raise  # NO automatic Home after fault/stop/connection loss
    return start


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['preview','teach-home','run'],default='preview',nargs='?')
    args=parser.parse_args()
    config=ROOT/'config/a0_commissioning.yaml'
    cfg=yaml.safe_load(config.read_text(encoding='utf-8'))
    robot=yaml.safe_load((ROOT/'config/ur3e_real.yaml').read_text(encoding='utf-8'))
    ip=str(robot['robot']['ip'])
    data,reference=registered(ROOT)
    cfg,_=resolve_config(cfg,data)
    target=target_for(reference,float(cfg['hover_z_add_mm']))
    print('Robot IP:',ip,'A0:',data['mapping']['A0'],'registration:',data['registration_id'])
    print('A0 reference (m/rad):',reference.tolist(),'\nA0 hover (m/rad):',target.tolist())
    from rtde_receive import RTDEReceiveInterface
    rr=RTDEReceiveInterface(ip); control=None
    try:
        p,q,_=state(rr,True)
        print('Actual TCP:',p.tolist(),'\nActual joints:',q.tolist())
        if args.mode=='preview':
            print('READ ONLY: no motion command sent.'); return
        bounds=checked_bounds(cfg,data,float(cfg['hover_z_add_mm']))
        expected=vec(cfg['expected_tcp_offset_m_rad'])
        if not inside(p,bounds) or not inside(target,bounds):
            raise ValueError('Current pose or A0 hover outside verified workspace / below clearance floor')
        homefile=ROOT/'calibration_v7/a0_commissioning/home.json'
        if args.mode=='teach-home':
            if input('Confirm taught safe Cartesian Home with verified TCP (type SAVE HOME): ').strip()!='SAVE HOME': return
            atomic_json(homefile,{'ip':ip,'registration_id':data['registration_id'],'pose':p.tolist(),'q':q.tolist(),'expected_tcp_offset':expected.tolist()})
            print('Home saved. No motion sent.'); return
        if robot['control']['mode']!='remote_control': raise ValueError('Only PolyScope 5 Remote Control supported by this test')
        # These explicit operator confirmations apply ONLY to this one-shot hover test.
        print('Verify TCP/payload/CoG, A0 physical corner mapping, robot Base +Z up, empty workcell, safety limits/E-stop, and path clearance for ALL links/tool/cables. No other program/client may command the robot.')
        if input(f'Type CHECKED {ip} to confirm supervised setup: ').strip()!=f'CHECKED {ip}': return
        if dashboard(ip,'is in remote control').lower()!='true' or not dashboard(ip,'programState').upper().startswith('STOPPED'):
            raise RuntimeError('Need Remote Control and no other program running')
        from rtde_control import RTDEControlInterface
        control=RTDEControlInterface(ip)
        def check_identity():
            if registered(ROOT)[0]['registration_id']!=data['registration_id']:
                raise RuntimeError('Registration changed; stop test')
        def check_tcp():
            actual=vec(control.getTCPOffset())
            if np.linalg.norm(actual[:3]-expected[:3])>.0005 or angle(actual,expected)>math.radians(.5):
                raise RuntimeError('Active TCP offset does not match verified configuration')
        check_identity(); check_tcp(); p,q,_=state(rr,True)
        home=None
        if homefile.exists():
            h=json.loads(homefile.read_text(encoding='utf-8'))
            if (h.get('ip')==ip and h.get('registration_id')==data['registration_id']
                    and h.get('expected_tcp_offset')==expected.tolist()): home=h
        route=plan(control,p,q,target,bounds,home)
        print('Planned Cartesian waypoints:',[(n,v.tolist()) for n,v in route])
        print('This is sampled IK/limit screening only; NOT collision verification. Inspect full swept path. Home is used only if direct path rejected BEFORE motion.')
        if input('If entire route is clear and supervised, type MOVE A0: ').strip()!='MOVE A0': return
        check_tcp()
        if not control.isProgramRunning(): raise RuntimeError('Control program not running')
        actual=execute(control,rr,p,q,route,bounds,check_identity)
        result={'registration_id':data['registration_id'],'target':target.tolist(),'actual':actual.tolist(),'xyz_error_mm':float(np.linalg.norm(actual[:3]-target[:3])*1000),'orientation_error_deg':math.degrees(angle(actual,target)),'route':[n for n,_ in route]}
        atomic_json(ROOT/'calibration_v7/a0_commissioning/result.json',result)
        print('PASS: A0 hover reached. Robot holds position. No descent / gripping.\n',json.dumps(result,indent=2))
    finally:
        if control is not None:
            try: control.stopScript()
            except Exception: print('Unable to stop control script; check pendant')
            try: control.disconnect()
            except Exception: pass
        rr.disconnect()

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('Cancelled. Check robot stationary on pendant.'); raise SystemExit(130)
    except Exception as e: print('ABORT:',e); raise SystemExit(1)
