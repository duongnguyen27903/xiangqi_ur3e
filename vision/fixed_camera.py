"""V7 planar localization. All Base positions are metres, image coordinates pixels.
No robot control, no automatic acceptance of measured data.
"""
from __future__ import annotations
import json, time, csv, uuid
from pathlib import Path
from collections import deque
import cv2
import numpy as np
from robot_controller.board_geometry import BoardGeometry

CORNERS = ('A0','A8','J0','J8')
CELLS = tuple(f'{chr(65+r)}{c}' for r in range(10) for c in range(9))
GRID_CORNERS = np.float32([[0,0],[8,0],[0,9],[8,9]])
FIT = ('A0','A8','J0')
CHECK = ('J8','E4','B7','I1')

def rc(cell):
    if cell not in CELLS: raise ValueError('Invalid cell')
    return ord(cell[0])-65, int(cell[1])

def matrix(corners, shape):
    p = np.asarray(corners, dtype=np.float32)
    h,w = shape[:2]
    if p.shape != (4,2) or not np.isfinite(p).all(): raise ValueError('Invalid 4 corners')
    if (p < 0).any() or (p[:,0]>=w).any() or (p[:,1]>=h).any(): raise ValueError('Corners outside image')
    poly = p[[0,1,3,2]]
    if not cv2.isContourConvex(poly) or abs(cv2.contourArea(poly)) < 0.05*w*h:
        raise ValueError('Invalid/too small board quadrilateral')
    m = cv2.getPerspectiveTransform(p, GRID_CORNERS)
    if not np.isfinite(m).all() or abs(np.linalg.det(m))<1e-12: raise ValueError('Degenerate transform')
    return m

def transform(m, points):
    p = np.asarray(points, dtype=np.float64).reshape(-1,2)
    q = np.c_[p,np.ones(len(p))] @ np.asarray(m).T
    if not np.isfinite(q).all() or (abs(q[:,2])<1e-10).any(): raise ValueError('Invalid projection')
    return q[:,:2]/q[:,2:]

def grid_pixels(m):
    return transform(np.linalg.inv(m), [(rc(c)[1],rc(c)[0]) for c in CELLS])

def geometry(samples):
    return BoardGeometry.from_calibration({f'p{rc(c)[0]}{rc(c)[1]}_tcp_pose_m_rad':samples[c] for c in FIT})

def assess(samples, threshold_rms=0.002, threshold_max=0.003):
    g=geometry(samples)
    errors=[]
    for c in CHECK:
        if c not in samples: continue
        p=np.asarray(samples[c],float); pred=np.asarray(g.cell_pose(*rc(c)))
        if p.shape!=(6,) or not np.isfinite(p).all() or np.max(abs(p[3:]-pred[3:]))>0.03:
            raise ValueError(f'{c}: invalid pose or different tool orientation')
        e=p[:3]-pred[:3]
        errors.append({'cell':c,'xy_mm':float(np.linalg.norm(e[:2])*1000),'xyz_mm':float(np.linalg.norm(e)*1000)})
    rms=float(np.sqrt(np.mean([e['xyz_mm']**2 for e in errors]))) if errors else None
    mx=max((e['xyz_mm'] for e in errors),default=None)
    return {'checks':errors,'rms_xyz_mm':rms,'max_xyz_mm':mx,'pass':len(errors)==len(CHECK) and rms<=threshold_rms*1000 and mx<=threshold_max*1000}

def atomic_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

class FixedCamera:
    def __init__(self, path, min_score=0.35, drift_px=5, stable_frames=8):
        self.path=Path(path); self.min_score=min_score; self.drift_px=drift_px
        self.frames=deque(maxlen=stable_frames); self.latest=None; self.live=None; self.raw=None
        self.data={'version':1,'corners':None,'image_wh':None,'samples':{},'top_pixels':{},'top_checks':{},'board_pixel_checks':{},'camera_profile_confirmed':False,'tcp_datum_confirmed':False}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding='utf-8')))
    def save(self): atomic_json(self.path,self.data)
    def observe(self, frame_rgb, corners, scores):
        self.latest=None; self.live=None
        h,w=frame_rgb.shape[:2]; p=np.asarray(corners,float); s=np.asarray(scores,float).reshape(-1)
        try:
            if s.shape!=(4,): raise ValueError("Expected four diagnostic scores")
            # SimCC scores are diagnostic only; validate coordinates, not confidence.
            m=matrix(p,(h,w))
        except ValueError:
            self.frames.clear(); raise
        if self.frames and self.frames[-1][0]!=(w,h): self.frames.clear()
        self.frames.append(((w,h),p.copy()))
        self.latest=(time.monotonic(),frame_rgb.copy(),p.copy(),s.copy())
        self.live=m
        return m
    def remember_raw(self, frame):
        self.raw=(time.monotonic(),frame.copy())
    def raw_frame(self):
        if self.raw is None or time.monotonic()-self.raw[0]>5:
            raise ValueError('No fresh camera image; start camera')
        return self.raw[1]
    def invalidate(self): self.latest=None; self.live=None; self.frames.clear()
    def require_fresh(self):
        if self.latest is None or time.monotonic()-self.latest[0]>5: raise ValueError('No fresh valid camera frame (<=5s). Start camera.')
        return self.latest
    def freeze(self, confirmed):
        self.require_fresh()
        if not confirmed: raise ValueError('Confirm camera/board rigid and corner labels correct first')
        # Freeze the latest valid frame immediately, regardless of score/history.
        _, frame, med, _ = self.require_fresh()
        self.save_corners(frame, med, 'onnx')
    def save_corners(self, frame, corners, source):
        if source != "onnx": raise ValueError("Only ONNX corner locking is supported")
        med=np.asarray(corners,float)
        h,w = frame.shape[:2]; wh=(w,h); matrix(med,(h,w))
        if self.data.get("corners") is not None:
            atomic_json(self.path.with_name("board_session_backup.json"), self.data)
        # A new lock invalidates the old physical registration.
        self.data.update(corners=med.tolist(),image_wh=list(wh),corner_source=source,lock_id=uuid.uuid4().hex,samples={},top_pixels={},top_checks={},board_pixel_checks={},camera_profile_confirmed=True,tcp_datum_confirmed=False)
        self.save()
    def saved_lock(self):
        """Validate persisted image registration, independent of live visibility.

        Only for collecting read-only robot reference poses. It is not a live
        camera validation and does not authorize export, game or motion.
        """
        if self.data.get('corners') is None: raise ValueError('Lock board corners first')
        wh=self.data.get('image_wh')
        if not isinstance(wh,(list,tuple)) or len(wh)!=2 or not all(isinstance(v,int) and v>0 for v in wh):
            raise ValueError('Invalid saved camera resolution; lock board again')
        w,h=wh
        return matrix(self.data['corners'],(h,w))
    def locked(self):
        _,frame,p,_=self.require_fresh(); h,w=frame.shape[:2]
        if self.data['corners'] is None: raise ValueError('Lock board corners first')
        if list(self.data['image_wh'])!=[w,h]: raise ValueError('Camera resolution changed; re-lock/recalibrate')
        if np.max(np.linalg.norm(p-np.asarray(self.data['corners']),axis=1))>self.drift_px:
            raise ValueError('Camera/board drift; calibration blocked')
        return self.saved_lock()
    def record_pose(self,cell,pose,confirmed):
        self.saved_lock()
        if not confirmed: raise ValueError('Confirm same active TCP, fixed orientation and verified board-contact datum')
        if cell not in FIT+CHECK: raise ValueError('Select calibration or validation cell')
        p=np.asarray(pose,float)
        if p.shape!=(6,) or not np.isfinite(p).all(): raise ValueError('Need 6 finite pose values in m/rad')
        self.data['samples'][cell]=p.tolist(); self.data['tcp_datum_confirmed']=True
        if cell in FIT:
            for c in CHECK: self.data['samples'].pop(c,None)
        self.save()
    def record_board_pixel(self,cell,uv,confirmed):
        self.locked()
        if not confirmed or cell not in ('E4','B7','I1'): raise ValueError('Confirm actual board intersection pixel; use E4/B7/I1')
        u,v=map(float,uv); w,h=self.data['image_wh']
        if not (0<=u<w and 0<=v<h): raise ValueError('Pixel outside frame')
        self.data['board_pixel_checks'][cell]=[u,v]; self.save()
    def board_pixel_report(self):
        m=self.locked(); g=geometry(self.data['samples']); errs={}
        for c,uv in self.data['board_pixel_checks'].items():
            col,row=transform(m,[uv])[0]; r,k=rc(c)
            e=(col-k)*np.asarray(g.col_step)+(row-r)*np.asarray(g.row_step)
            errs[c]=float(np.linalg.norm(e)*1000)
        return {'errors_mm':errs,'pass':all(c in errs for c in ('E4','B7','I1')) and max(errs.values(),default=999)<=3}
    def record_top(self,cell,uv,confirmed):
        self.locked()
        if not confirmed: raise ValueError('Confirm marker centered at this cell, at measured piece-top height')
        if cell not in CORNERS+CHECK: raise ValueError('Select top-plane corner/check cell')
        u,v=map(float,uv); w,h=self.data['image_wh']
        if not (0<=u<w and 0<=v<h): raise ValueError('Pixel outside frame')
        if cell in CORNERS:
            self.data['top_pixels'][cell]=[u,v]; self.data['top_checks']={}
        else: self.data['top_checks'][cell]=[u,v]
        self.save()
    def top_matrix(self):
        self.locked(); w,h=self.data['image_wh']
        if not all(c in self.data['top_pixels'] for c in CORNERS): raise ValueError('Need 4 top-plane reference pixels')
        return matrix([self.data['top_pixels'][c] for c in CORNERS],(h,w))
    def top_report(self):
        m=self.top_matrix(); g=geometry(self.data['samples']); errs={}
        for c,uv in self.data['top_checks'].items():
            col,row=transform(m,[uv])[0]; r,k=rc(c)
            e=(col-k)*np.asarray(g.col_step)+(row-r)*np.asarray(g.row_step)
            errs[c]=float(np.linalg.norm(e)*1000)
        # J8 is a fit point of top plane, so never a held-out top check.
        return {'errors_mm':errs,'pass':all(c in errs for c in ('E4','B7','I1')) and max(errs.values(),default=999)<=3}
    def report(self):
        result={'mode':'READ_ONLY','motion_authorized':False,'locked':False,'samples':self.data['samples'],'camera_wh':self.data['image_wh']}
        result['saved_lock']=False
        try: self.saved_lock(); result['saved_lock']=True
        except ValueError as e: result['saved_lock_error']=str(e)
        result['pose_capture_available']=result['saved_lock']
        try: self.locked(); result['locked']=True
        except ValueError as e: result['lock_error']=str(e)
        try: result['board_validation']=assess(self.data['samples'])
        except (KeyError,ValueError) as e: result['board_validation']={'pass':False,'error':str(e)}
        try: result['board_pixel_validation']=self.board_pixel_report()
        except (KeyError,ValueError) as e: result['board_pixel_validation']={'pass':False,'error':str(e)}
        try: result['top_validation']=self.top_report()
        except (KeyError,ValueError) as e: result['top_validation']={'pass':False,'error':str(e)}
        return result
    def cell_table(self):
        m=self.locked(); pixels=grid_pixels(m); samples=self.data['samples']; g=geometry(samples) if all(c in samples for c in FIT) else None
        return [{'cell':c,'row':rc(c)[0],'col':rc(c)[1],'pixel_uv':uv.tolist(),'board_reference_tcp_pose_m_rad':g.cell_pose(*rc(c)) if g else None} for c,uv in zip(CELLS,pixels)]
    def export(self, directory):
        rows=self.cell_table(); report=self.report(); directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
        payload={'version':1,'units':'m/rad, px','created_unix':time.time(),'motion_authorized':False,'coordinate_validation_pass':report['locked'] and report['board_validation']['pass'] and report['board_pixel_validation']['pass'],'report':report,'calibration':self.data,'cells':rows}
        out=directory/'board_coordinates.json'; atomic_json(out,payload)
        csv_path=directory/'board_coordinates.csv'
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(['cell','row','col','u_px','v_px','x_m','y_m','z_m','rx_rad','ry_rad','rz_rad'])
            for x in rows: w.writerow([x['cell'],x['row'],x['col'],*x['pixel_uv'],*(x['board_reference_tcp_pose_m_rad'] or ['']*6)])
        return str(out),str(csv_path)
    def piece_candidates(self,detections):
        m=self.top_matrix(); g=geometry(self.data['samples']); report=self.report()
        if not report['board_validation']['pass'] or not report['board_pixel_validation']['pass'] or not report['top_validation']['pass']: raise ValueError('Independent board and top-plane checks must pass')
        out=[]
        for d in detections:
            if d.piece_code is None: continue
            col,row=transform(m,[d.center_uv])[0]; r,k=int(round(row)),int(round(col))
            if not (0<=r<10 and 0<=k<9) or np.hypot(row-r,col-k)>0.35: continue
            p=np.asarray(g.p00)+col*np.asarray(g.col_step)+row*np.asarray(g.row_step)
            out.append({'cell':f'{chr(65+r)}{k}','piece':d.piece_code,'confidence':d.confidence,'pixel_uv':list(d.center_uv),'board_reference_xyz_m':p.tolist(),'motion_authorized':False})
        # Ambiguous assignment is rejected, not silently resolved.
        counts={c:sum(x['cell']==c for x in out) for c in {x['cell'] for x in out}}
        return [x for x in out if counts[x['cell']]==1]
