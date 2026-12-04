"""V7.23 UI bridge: controller-native planning, explicit reviewed execution.
Do not treat model screening as collision certification or authorize auto play.
"""
import math
import uuid
import numpy as np
import yaml
from robot_controller.board_test import BoardTest, motion, cycle, atomic_json
from robot_controller.adaptive_motion import survey_for, choose_route, NOTICE, RouteRejected
from robot_controller.alternative_preview import choose_alternative_preview, geometry_diagnostics

LINEAR_OPTIONS=(.05,.1,.25,.5,.75,1.,1.5,2.,3.)
JOINT_OPTIONS=(.15,.3,.5,1.,2.,3.14)
# The published TCP peak is model/version dependent; high settings are requests for preview only.
LINEAR_CHOICES=[(f"{v:g} m/s" + (" (Max tham chiếu; chỉ xem trước)" if v==3. else " (chỉ xem trước)" if v>.1 else ""),v) for v in LINEAR_OPTIONS]
JOINT_CHOICES=[(f"{v:g} rad/s" + (" (Max chung; chỉ xem trước)" if v==3.14 else " (chỉ xem trước)" if v>.15 else ""),v) for v in JOINT_OPTIONS]

class AdaptiveBoardTest(BoardTest):
    def __init__(self,registration,hover):
        super().__init__(registration,hover);self.pending=None
    def clear(self):self.pending=None;self.last=None
    def settings(self):
        cfg=yaml.safe_load((self.reg.root/'config/board_test.yaml').read_text(encoding='utf-8')) or {}
        return float(cfg.get('transit_z_add_mm',100)),float(cfg.get('proxy_review_margin_mm',5))
    def preview(self,cell,clearance):
        d=super().preview(cell,clearance);d['note']='Requested hover only; actual selected height is in native plan. No motion.';return d
    def identity(self):
        return self.reg.load()['registration_id']
    def planning_context(self,cell,expected,ip):
        reg=self.reg.load();identity=reg['registration_id']
        cells={r['cell']:r['reference_tcp_pose_m_rad'] for r in reg['cells']}
        board=self.reg.board_settings()
        survey,nodes,source_path=survey_for(self.reg.root,identity,expected,ip,cells)
        return identity,cells,board,survey,nodes,source_path,None
    def plan(self,cell,clearance,speed,home=False,destination=None,joint_speed=.15):
        self.clear();log={'cell':'HOME' if home else cell,'destination':destination,'stage':'target','motion_command_attempted':False,'motion_accepted':False,'gripper_actuated':False,'dry_run':True,'motion_authorized':False,'real_collision_validated':False,'notice':NOTICE,'reached':False}
        try:
            speed=float(speed)
            joint_speed=float(joint_speed)
            if speed not in LINEAR_OPTIONS or joint_speed not in JOINT_OPTIONS:raise ValueError('Invalid speed selection')
            preview_only=speed>.1 or joint_speed>.15
            log.update(requested_linear_speed_m_s=speed,requested_joint_speed_rad_s=joint_speed,linear_accel_m_s2=.03,joint_accel_rad_s2=.2,speed_preview_only=preview_only)
            if preview_only:log['speed_notice']='Higher-speed request is preview only; actual route/speed not validated. Choose <=0.1 m/s and 0.15 rad/s for supervised commissioning.' 
            clearance=float(clearance);home_q=self.home_q();cfg=self.hover.direct_config_status();ip=cfg['robot_ip'];expected=motion.vec(cfg['expected_tcp_offset_m_rad'])
            identity,cells,board,survey,nodes,source_path,model=self.planning_context(cell,expected,ip)
            preferred,margin=self.settings()
            log.update(registration_id=identity,home_q_rad=home_q.tolist(),requested_z_add_mm=clearance,survey_source=source_path,preferred_transit_z_add_mm=preferred,proxy_review_margin_mm=margin)
            log['stage']='rtde_receive'
            with self.hover.receive(ip) as rr:
                try:
                    motion.state(rr,True);log['stage']='rtde_control'
                    with self.hover.control(ip) as ctl:
                        log['stage']='check_tcp';self.hover.check_tcp(ctl,expected);pos,q,_=motion.state(rr,True)
                        log.update(stage='adaptive_plan',start_m_rad=pos.tolist(),start_q_rad=q.tolist())
                        alternate=False
                        args=(ctl,pos,q,home_q,cells,nodes,survey,cell,destination,clearance,preferred,board['contact_z_mm'],board['piece_height_mm'])
                        kwargs=dict(home_only=home,margin_mm=margin,model=model)
                        try:planner,work,h,attempts=choose_route(*args,**kwargs)
                        except RouteRejected as original:
                            attempts=getattr(original,'attempts',[])
                            log['height_attempts']=attempts
                            # Do not search around a rejected low approach or invalid input.
                            if not ((home and any(a.get('reason') for a in attempts)) or any(any(x in a.get('reason','') for x in ('_transfer_L:','_approach_J:','home_J:')) for a in attempts)):raise
                            try:
                                planner,work,h,extra=choose_alternative_preview(*args,**kwargs)
                                log['alternate_attempts']=extra;alternate=True
                            except RouteRejected as failure:
                                log['alternate_attempts']=getattr(failure,'attempts',[])
                                log['alternate_error']=str(failure)
                                raise original

                        after,aq,_=motion.state(rr,True)
                        if not motion.arrived(after,pos) or np.max(abs(aq-q))>.005:raise RuntimeError('Robot moved during preview; re-plan')
                    log['robot_status']=self.hover.robot_snapshot(rr)
                except Exception:
                    log['robot_status']=self.hover.robot_snapshot(rr);raise
            if self.identity()!=identity:raise RuntimeError('Registration changed')
            token=uuid.uuid4().hex
            log.update(stage='review_required',plan_id=token,native_sample_screened=True,selected_z_add_mm=work,transit_z_add_mm=h,transit_z_m=(board['contact_z_mm']+h)/1000,height_adjusted=work!=clearance,height_attempts=attempts,planned_route=planner.report(),review_required=True)
            if not home:
                target,_=self.target(cell,work);log['target_m_rad']=target.tolist()
                if destination:log['destination_m_rad']=self.target(destination,work)[0].tolist()
            if alternate:
                log.update(stage='alternate_preview_only',plan_id=None,review_required=False,alternate_preview_only=True)
                physical=self.reg.board_settings()
                try:log['geometry_diagnostics']=geometry_diagnostics(log['planned_route'],physical['contact_z_mm'],physical['piece_height_mm'])
                except ValueError as e:log['geometry_diagnostics']={'error':str(e),'scope':'diagnostic only'}
            elif preview_only:
                log.update(stage='speed_preview_only',plan_id=None,review_required=False)
            else:self.pending=(token,planner,log.copy(),ip,expected,speed,home,cell,destination,home_q,preferred,margin,joint_speed)
        except Exception as e:
            log['error']=str(e)
            if hasattr(e,'attempts'):log['height_attempts']=e.attempts
        atomic_json(self.directory/'last_plan.json',log);return log
    def can_review(self,token):
        return bool(token and self.pending and token==self.pending[0])

    def execute_reviewed(self,token,confirmed):
        # A missing checkbox or stale browser token must not consume a valid plan.
        if not self.can_review(token):
            return {'stage':'plan_invalid','error':'Tuyến không còn hợp lệ. Hãy lập tuyến mới.','motion_command_attempted':False,'reached':False}
        if not confirmed:
            return {'stage':'review_required','error':'Đánh dấu xác nhận ngay trên nút chạy. Tuyến vẫn được giữ.','plan_id':token,'motion_command_attempted':False,'reached':False}
        # Consume once, before opening RTDE. No repeat after any execution attempt.
        pending=self.pending;self.pending=None;self.last=None
        _,planner,log,ip,expected,speed,home,cell,destination,home_q,preferred,margin,joint_speed=pending
        if speed not in (.05,.1) or joint_speed!=.15:
            return {"error":"Speed not commissioned", "motion_command_attempted":False,"reached":False}
        log.update(stage='review_recheck',dry_run=False,review_confirmed=True)
        try:
            def check_identity():
                if self.identity()!=log['registration_id']:raise RuntimeError('Registration changed; re-plan')
                if not np.array_equal(self.home_q(),home_q) or self.settings()!=(preferred,margin):raise RuntimeError('Motion settings changed; re-plan')
            check_identity();cfg=self.hover.direct_config_status()
            if cfg['robot_ip']!=ip or not np.allclose(cfg['expected_tcp_offset_m_rad'],expected,atol=1e-6,rtol=0):raise RuntimeError('Robot configuration changed')
            log['stage']='rtde_receive'
            with self.hover.receive(ip) as rr:
                try:
                    pos,q,_=motion.state(rr,True)
                    if not motion.arrived(pos,np.array(log['start_m_rad'])) or np.max(abs(q-np.array(log['start_q_rad'])))>.005:raise RuntimeError('Robot start changed; re-plan')
                    log['stage']='rtde_control'
                    with self.hover.control(ip) as ctl:
                        self.hover.check_tcp(ctl,expected);planner.ctl=ctl
                        # Execute only the exact reviewed leg list. No new height selection or automatic retries.
                        actual,aq=cycle.execute(ctl,rr,planner.legs,log,speed,check_identity,joint_speed=joint_speed,joint_accel=.2,linear_accel=.03,pre_leg=planner.recheck,post_leg=planner.check_end)
                        log.update(stage='reached',reached=True,actual_m_rad=actual.tolist(),actual_q_rad=aq.tolist())
                        if home or destination:log['home_reached']=cycle.at_home(aq,home_q)
                        else:log['xyz_error_mm']=float(np.linalg.norm(actual[:3]-np.array(log['target_m_rad'])[:3])*1000)
                    log['robot_status']=self.hover.robot_snapshot(rr)
                except Exception:
                    log['robot_status']=self.hover.robot_snapshot(rr);raise
        except Exception as e:log.update(error=str(e),reached=False)
        atomic_json(self.directory/'last_result.json',log)
        if log['reached'] and not home and destination is None:self.last=log.copy()
        return log
    def run(self,cell,clearance,speed,confirmed,home=False,destination=None):
        # Old API no longer bypasses review in production.
        return self.plan(cell,clearance,speed,home,destination)
