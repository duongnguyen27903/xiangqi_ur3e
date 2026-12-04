"""Stationary controller-query survey. No motion, no automatic path approval."""
import csv
import json
import math
import html
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from vision.fixed_camera import CELLS, atomic_json
from robot_controller import test_a0_motion as motion

HEIGHTS = (20, 30, 50, 75, 100, 150)
# Actual joint configuration recorded at J8 in the user's 1.20 RTDE log.
# Used only as an IK search seed, never as a commanded joint target.
J8_LOG_Q = np.array([0.09106183052062988, -1.8930837116637171, 2.322756592427389, -1.9991899929442347, -1.5678098837481897, -1.4831679503070276])
STATUS = {'candidate':'Có nghiệm + giới hạn gốc đạt', 'no_ik':'Không tìm được IK',
          'pose_limit':'Pose bị bộ điều khiển từ chối', 'joint_limit':'Nghiệm khớp vượt giới hạn',
          'not_checked':'Chưa kiểm tra'}
COLORS = {'candidate':'#bce1cf','no_ik':'#f1bdb7','pose_limit':'#f1bdb7',
          'joint_limit':'#f4d6a0','not_checked':'#e4e5e7'}


def probe(ctl, pose, seeds):
    """Check the actual controller, not a nominal URDF. Pose limit API is not seed-specific."""
    p=motion.vec(pose).tolist()
    attempts=[]
    native=bool(ctl.isPoseWithinSafetyLimits(p))
    for name, seed in seeds:
        qnear=motion.vec(seed).tolist()
        has=bool(ctl.getInverseKinematicsHasSolution(p,qnear))
        a={'seed':name,'ik':has,'q_rad':None,'joint_limits':None}
        if has:
            q=motion.vec(ctl.getInverseKinematics(p,qnear)).tolist()
            a.update(q_rad=q,joint_limits=bool(ctl.isJointsWithinSafetyLimits(q)))
        attempts.append(a)
    valid=[a for a in attempts if a['ik'] and a['joint_limits']]
    if not any(a['ik'] for a in attempts): status='no_ik'
    elif not native: status='pose_limit'
    elif not valid: status='joint_limit'
    else: status='candidate'
    return {'status':status,'native_pose_limits':native,'attempts':attempts,
            'candidate_q_rad':valid[0]['q_rad'] if status=='candidate' else None,
            'collision_status':'unknown','motion_authorized':False}


class ReachabilitySurvey:
    def __init__(self, registration, hover, board_test):
        self.reg=registration; self.hover=hover; self.board_test=board_test
        self.directory=Path(registration.root)/'calibration_v7/reachability'
        self.report_path=self.directory/'reachability.json'
        self.csv_path=self.directory/'reachability.csv'
        self.obs_path=self.directory/'observations.json'

    def load(self):
        if not self.report_path.exists(): raise ValueError('Chưa khảo sát. Nhấn nút khảo sát 540 pose.')
        d=json.loads(self.report_path.read_text(encoding='utf-8'))
        if d['registration_id']!=self.reg.load()['registration_id']:
            raise ValueError('Ánh xạ bàn cờ đã đổi; cần khảo sát lại.')
        return d

    def save(self, d):
        atomic_json(self.report_path,d)
        temp=self.csv_path.with_suffix('.csv.tmp')
        with temp.open('w',encoding='utf-8-sig',newline='') as f:
            fields=['cell','z_add_mm','x_mm','y_mm','z_mm','radius_xy_mm','status','native_pose_limits','ik_any','joint_limits_any','candidate_q_rad','collision_status','motion_authorized']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for item in d['rows']:
                p=item['pose_m_rad']; a=item.get('attempts',[])
                w.writerow(dict(cell=item['cell'],z_add_mm=item['z_add_mm'],x_mm=p[0]*1000,y_mm=p[1]*1000,z_mm=p[2]*1000,radius_xy_mm=item['radius_xy_mm'],status=item['status'],native_pose_limits=item.get('native_pose_limits'),ik_any=any(x['ik'] for x in a) if a else '',joint_limits_any=any(x['joint_limits'] for x in a) if a else '',candidate_q_rad=json.dumps(item.get('candidate_q_rad')),collision_status='unknown',motion_authorized=False))
        temp.replace(self.csv_path)

    def run(self, progress=lambda n,total:None):
        reg=self.reg.load(); identity=reg['registration_id']
        rows=[]
        cells={r['cell']:r for r in reg['cells']}
        for h in HEIGHTS:
            for cell in CELLS:
                p=motion.vec(cells[cell]['reference_tcp_pose_m_rad']).copy();p[2]+=h/1000
                rows.append(dict(cell=cell,z_add_mm=h,pose_m_rad=p.tolist(),radius_xy_mm=float(np.linalg.norm(p[:2])*1000),status='not_checked',collision_status='unknown',motion_authorized=False))
        cfg=self.hover.direct_config_status();ip=cfg['robot_ip'];expected=motion.vec(cfg['expected_tcp_offset_m_rad'])
        d=dict(schema=1,registration_id=identity,started_utc=datetime.now(timezone.utc).isoformat(),robot_ip=ip,
               expected_tcp_offset_m_rad=expected.tolist(),heights_mm=list(HEIGHTS),rows=rows,complete=False,
               checked_count=0,motion_command_attempted=False,motion_authorized=False,stage='rtde_receive',
               note='Stationary native IK/limit query only. No self/environment collision model; no route or clearance validation.')
        self.save(d)
        try:
            with self.hover.receive(ip) as rr:
                p0,q0,_=motion.state(rr,True)
                d['start_pose_m_rad']=p0.tolist();d['start_q_rad']=q0.tolist()
                d['stage']='rtde_control'
                with self.hover.control(ip) as ctl:
                    d['stage']='check_tcp';self.hover.check_tcp(ctl,expected)
                    seeds=[('actual',q0)]
                    home=self.board_test.home_q()
                    if not np.allclose(home,q0,atol=.01,rtol=0):seeds.append(('home_reference',home))
                    if not any(np.allclose(J8_LOG_Q,q,atol=.01,rtol=0) for _,q in seeds):
                        seeds.append(('J8_user_log_reference',J8_LOG_Q.copy()))
                    d['seeds']=[{'name':name,'q_rad':q.tolist()} for name,q in seeds]
                    d['stage']='survey'
                    for i,row in enumerate(rows):
                        d['active_cell']=row['cell'];d['active_z_add_mm']=row['z_add_mm']
                        if not ctl.isConnected() or not ctl.isProgramRunning(): raise RuntimeError('RTDE control connection/program stopped')
                        _,q,_=motion.state(rr,True)
                        if not np.allclose(q,q0,atol=.005,rtol=0): raise RuntimeError('Robot position changed during stationary survey')
                        row.update(probe(ctl,row['pose_m_rad'],seeds))
                        d['checked_count']=i+1
                        if i%10==0 or i+1==len(rows):progress(i+1,len(rows))
                        if (i+1)%90==0:self.save(d)
                    motion.state(rr,True)
                if self.reg.load()['registration_id']!=identity:raise RuntimeError('Registration changed during survey')
            d.update(complete=True,stage='complete')
        except Exception as exc:
            d['error']=str(exc)
            d['dashboard']={}
            for cmd in ('robotmode','safetystatus','programState','is in remote control'):
                try:d['dashboard'][cmd]=motion.dashboard(ip,cmd)
                except Exception as e:d['dashboard'][cmd]=str(e)
        d['finished_utc']=datetime.now(timezone.utc).isoformat();self.save(d)
        return d

    def observations(self):
        identity=self.reg.load()['registration_id']
        d=json.loads(self.obs_path.read_text(encoding='utf-8')) if self.obs_path.exists() else {}
        if d.get('registration_id')!=identity:return {'registration_id':identity,'items':{}}
        return d

    def mark(self,cell,note):
        if cell not in CELLS:raise ValueError('Invalid cell')
        d=self.observations(); note=str(note or '').strip()
        if not note:raise ValueError('Nhập mô tả vật cản / tự va chạm đã quan sát.')
        d['items'][cell]={'note':note,'utc':datetime.now(timezone.utc).isoformat()}
        atomic_json(self.obs_path,d)
        return d

    def summary(self,d):
        by_height={}
        for h in HEIGHTS:
            group=[r for r in d['rows'] if r['z_add_mm']==h]
            by_height[str(h)]={s:sum(r['status']==s for r in group) for s in STATUS}
        return {k:d[k] for k in ('registration_id','stage','checked_count','complete','motion_command_attempted','note') if k in d}|{'total':len(d['rows']),'by_z_add_mm':by_height,'error':d.get('error'),'failed_at': [d.get('active_cell'),d.get('active_z_add_mm')] if d.get('error') else None,'dashboard':d.get('dashboard')}

    def render(self,d,height,cell):
        height=int(height)
        if height not in HEIGHTS or cell not in CELLS:raise ValueError('Invalid selection')
        items={r['cell']:r for r in d['rows'] if r['z_add_mm']==height}
        obs=self.observations()['items']
        h='<div style="overflow:auto"><table style="width:100%;text-align:center;border-spacing:3px"><caption>+Z '+str(height)+' mm | A–J: hàng logic, 0–8: cột</caption><tr><th></th>'+''.join(f'<th>{i}</th>' for i in range(9))+'</tr>'
        for a in 'ABCDEFGHIJ':
            h+=f'<tr><th>{a}</th>'
            for i in range(9):
                c=f'{a}{i}';r=items[c];mark=' ⚠' if c in obs else ''
                color=COLORS[r['status']]; border='2px solid #333' if c==cell else '1px solid #aaa'
                title=html.escape(STATUS[r['status']]+('; '+obs[c]['note'] if c in obs else ''),quote=True)
                symbol={'candidate':'✓','no_ik':'×','pose_limit':'×','joint_limit':'!','not_checked':'–'}[r['status']]
                h+=f'<td title="{title}" style="background:{color};color:#202020;border:{border};padding:6px">{c}<br>{symbol}{mark}</td>'
            h+='</tr>'
        h+='</table></div><p>✓ Có nghiệm và kiểm tra gốc đạt (không đồng nghĩa an toàn va chạm); × IK/pose bị từ chối; ! giới hạn khớp; – chưa kiểm tra; ⚠ ghi chú va chạm thực tế.</p>'
        detail={'cell':cell,'observation':obs.get(cell),'collision_status':'unknown' if cell not in obs else 'reported_hazard','heights':[r for r in d['rows'] if r['cell']==cell], 'motion_authorized':False}
        return h,detail
