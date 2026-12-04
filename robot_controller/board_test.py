"""Explicit supervised grid-hover test. No automatic game or unattended sweep."""
import json
import math
import time
import numpy as np
import yaml
from vision.fixed_camera import atomic_json, CELLS
from robot_controller import test_a0_motion as motion
from robot_controller import motion_cycle as cycle
from robot_controller.registration_hover import DIRECT_SPEED_OPTIONS


class BoardTest:
    def __init__(self, registration, hover):
        self.reg=registration; self.hover=hover
        self.directory=registration.root/'calibration_v7/board_test'
        self.last=None

    def target(self, cell, clearance):
        data=self.reg.cell(cell)
        clearance=float(clearance)
        if not math.isfinite(clearance) or clearance<=self.reg.board_settings()['piece_height_mm']:
            raise ValueError('Z cộng thêm phải cao hơn mặt trên quân cờ; kiểm tra khoảng hở công cụ.')
        pose=motion.vec(data['reference_tcp_pose_m_rad']).copy();pose[2]+=clearance/1000
        return pose,data['registration_id']

    def home_q(self):
        path=self.reg.root/'config/board_test.yaml'
        cfg=yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}
        q=cfg.get('home_q_deg')
        if q is None: q=cycle.HOME_DEG
        return np.deg2rad(motion.vec(q))

    def transit_z(self):
        path=self.reg.root/'config/board_test.yaml'
        cfg=yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}
        clearance=float(cfg.get('transit_z_add_mm',100))
        if not math.isfinite(clearance) or clearance<=self.reg.board_settings()['piece_height_mm']:
            raise ValueError('Invalid transit clearance')
        return (self.reg.board_settings()['contact_z_mm']+clearance)/1000

    def preview(self,cell,clearance):
        target,identity=self.target(cell,clearance)
        return {'cell':cell,'target_m_rad':target.tolist(),'registration_id':identity,'motion_sent':False}

    def run(self, cell, clearance, speed, confirmed, home=False, destination=None):
        self.last=None
        log={'cell':'HOME' if home else cell,'stage':'confirmation','motion_command_attempted':False,'motion_accepted':False,'dry_run':destination is not None,'gripper_actuated':False}
        try:
            if not confirmed: raise ValueError('Xác nhận đường đi thông thoáng và có giám sát.')
            speed=float(speed)
            if speed not in DIRECT_SPEED_OPTIONS: raise ValueError('Invalid speed')
            log['stage']='target'; q_home=self.home_q(); log['home_q_rad']=q_home.tolist()
            transit=self.transit_z();log['transit_z_m']=transit
            if not home:
                target,identity=self.target(cell,clearance); log.update(target_m_rad=target.tolist(),registration_id=identity)
                if destination is not None:
                    dest,dest_id=self.target(destination,clearance)
                    if dest_id!=identity: raise ValueError('Registration changed')
                    log.update(destination=destination,destination_m_rad=dest.tolist())
            cfg=self.hover.direct_config_status(); ip=cfg['robot_ip']; expected=motion.vec(cfg['expected_tcp_offset_m_rad'])
            def identity_check():
                if not home and self.reg.cell(cell)['registration_id']!=identity: raise RuntimeError('Registration changed; abort cycle')
            log['stage']='rtde_receive'
            with self.hover.receive(ip) as rr:
                try:
                    motion.state(rr,True); log['stage']='rtde_control'
                    with self.hover.control(ip) as ctl:
                        log['stage']='check_tcp';self.hover.check_tcp(ctl,expected)
                        pos,q,_=motion.state(rr,True); log['start_m_rad']=pos.tolist()
                        planner=cycle.Planner(ctl,pos,q,q_home,transit,log)
                        if home: planner.return_home()
                        else:
                            planner.visit('source_'+cell,target)
                            if destination is not None:
                                planner.visit('destination_'+destination,dest);planner.return_home()
                        log['planned_route']=[leg.data() for leg in planner.legs]
                        actual,actual_q=cycle.execute(ctl,rr,planner.legs,log,speed,identity_check)
                        log.update(actual_m_rad=actual.tolist(),actual_q_rad=actual_q.tolist(),reached=True,stage='reached')
                        if home or destination is not None: log['home_reached']=cycle.at_home(actual_q,q_home)
                        else: log['xyz_error_mm']=float(np.linalg.norm(actual[:3]-target[:3])*1000)
                    log['robot_status']=self.hover.robot_snapshot(rr)
                except Exception:
                    log['robot_status']=self.hover.robot_snapshot(rr);raise
        except Exception as exc:
            log.update(error=str(exc),reached=False)
            if 'ip' in locals() and log['stage'] not in ('target','confirmation'):
                log['dashboard']={}
                for cmd in ('robotmode','safetystatus','programState','is in remote control'):
                    try:log['dashboard'][cmd]=motion.dashboard(ip,cmd)
                    except Exception as e:log['dashboard'][cmd]=str(e)
        atomic_json(self.directory/'last_result.json',log)
        if log.get('reached') and not home and destination is None: self.last=log.copy()
        return log

    def verify(self,cell):
        if not self.last or self.last['cell']!=cell or self.last['registration_id']!=self.reg.cell(cell)['registration_id']:
            raise ValueError('Chưa có lần đến đích thành công cho điểm đang chọn.')
        path=self.directory/'verified.json'; identity=self.last['registration_id']
        d=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        if d.get('registration_id')!=identity: d={'registration_id':identity,'cells':{}}
        d['cells'][cell]={'actual_m_rad':self.last['actual_m_rad'],'target_m_rad':self.last['target_m_rad'],'xyz_error_mm':self.last['xyz_error_mm']}
        atomic_json(path,d);self.last=None
        return self.progress()

    def progress(self):
        result=self.reg.load(); path=self.directory/'verified.json'
        d=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        done=set(d.get('cells',{})) if d.get('registration_id')==result['registration_id'] else set()
        return {'verified_count':len(done),'total':90,'verified_cells':[c for c in CELLS if c in done],'remaining':[c for c in CELLS if c not in done]}
