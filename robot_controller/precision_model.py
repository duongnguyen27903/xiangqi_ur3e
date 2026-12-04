"""Research-only geometry for low-Z manipulation. Never authorizes hardware motion.
The envelope is not CAD, and the measured TCP contact datum is not a certified plane.
All dimensions in metres internally. Unknown accessories/cables remain unmodelled.
"""
from dataclasses import dataclass
import math
import numpy as np
from robot_controller.offline_planner import ProxyModel, frames, vec, segment_distance
from scipy.spatial.transform import Rotation

PROFILE = {'reference':'Apicoo SusGrip Smart Gripper manual, March 2025, section 2.1',
           'source_url':'https://apicoorobotics.com/wp-content/uploads/2025/04/Manual_2F_rev2f_4_2.pdf',
           'stroke_mm':128, 'tcp_offset_mm':175,
           'body_envelope_mm':[118,72,120], 'finger_length_mm':55,
           'finger_cross_section_mm':[12,24],
           'dimension_status':'body and finger envelope assumptions for legacy reference; finger cross section, flange offset and jaw axes not measured',
           'unmodelled':['yellow bracket','silver accessory','cables','exact finger linkage','factory calibration and swept volume'],
           'validated':False}

@dataclass(frozen=True)
class Piece:
    cell: str
    xy: tuple
    radius: float
    height: float


def scene_from_snapshot(snapshot, registration_id, diameter_mm, height_mm):
    """Fresh YOLO snapshot supplied by caller, never a saved log. Unknowns stay explicit."""
    if snapshot is None:
        return [], {'status':'unknown','note':'No occupancy snapshot; never assume empty board.'}
    if snapshot.get('error') or snapshot.get('mapping_blocked') or snapshot.get('registration_id')!=registration_id:
        raise ValueError('Ảnh YOLO lỗi hoặc không khớp đăng ký bàn cờ.')
    if snapshot.get('unassigned') or any(x.get('ambiguous') for x in snapshot.get('candidates',[])):
        raise ValueError('YOLO còn quân chưa gán / trùng ô; kiểm tra lại ảnh trước khi lập mô hình.')
    diameter=float(diameter_mm);height=float(height_mm)
    if not math.isfinite(diameter) or not 0<diameter<=100 or not math.isfinite(height) or height<=0:
        raise ValueError('Đường kính/chiều cao quân không hợp lệ.')
    pieces=[]; seen=set()
    for d in snapshot.get('candidates',[]):
        cell=d['cell']; xy=np.asarray(d['reference_xyz_mm'][:2],float)/1000
        if cell in seen or xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('Invalid piece snapshot')
        seen.add(cell);pieces.append(Piece(cell,tuple(xy),diameter/2000,height/1000))
    return pieces, {'status':'snapshot_unverified','count':len(pieces),'mapping_mode':snapshot.get('mapping_mode'),
                    'diameter_mm':diameter,'note':'YOLO may miss pieces; diameter and XY need physical verification.'}


def box_bounds(T,center,size):
    """World AABB enclosing a local oriented box, deliberately pessimistic."""
    center=np.asarray(center,float); half=np.asarray(size,float)/2
    c=T[:3,:3]@center+T[:3,3]; h=np.abs(T[:3,:3])@half
    return c-h,c+h


def box_gap(a,b):
    lo,hi=a; l2,h2=b
    sep=np.maximum(l2-hi,lo-h2)
    if np.any(sep>0):return float(np.linalg.norm(np.maximum(sep,0)))
    return float(np.max(sep))


def capsule_box_lower(a,b,r,box):
    # Enclose capsule in AABB: conservative overlap indication, not exact distance.
    return box_gap((np.minimum(a,b)-r,np.maximum(a,b)+r),box)


class PrecisionModel:
    def __init__(self,table_z,piece_height,pieces=(),opening_mm=60):
        self.floor=float(table_z);self.height=float(piece_height);self.pieces=tuple(pieces)
        self.opening=float(opening_mm)/1000
        if not math.isfinite(self.opening) or not 0<=self.opening<=.130:raise ValueError('Invalid jaw opening')
        self.arm=ProxyModel(table_z,0)
    def tool_boxes(self,q):
        T=frames(q)[-1]
        # The manufacturer envelope is referenced to flange, not to the calibrated TCP.
        # Assumptions: gripper X opening axis, 175 mm from flange to TCP, nominal finger
        # tip 170 mm from flange. The custom attachment and real finger geometry are unknown.
        parts=[('body',[0,0,-.115],[.118,.072,.120]),
               ('flange',[0,0,-.170],[.090,.090,.010])]
        for sign,name in [(-1,'finger_left'),(1,'finger_right')]:
            parts.append((name,[sign*(self.opening/2+.006),0,-.0325],[.012,.024,.055]))
        return [(n,box_bounds(T,c,s)) for n,c,s in parts]
    def check(self,q,*,target=None,allow_finger_contact=False,held=None,held_center_local=None):
        q=vec(q); caps=self.arm.capsules(q)[:-1]; boxes=self.tool_boxes(q); gaps=[]
        for i,(n,a,b,r) in enumerate(caps):
            if i>=2:gaps.append((min(a[2],b[2])-r-self.floor,n+'/table'))
            for j in range(i+2,len(caps)):
                if (i,j) in ((3,5),(4,6)):continue
                m,c,d,s=caps[j];gaps.append((segment_distance(a,b,c,d)-r-s,n+'/'+m))
        # Near-wrist assembly is not resolved; don't claim its collision coverage.
        for n,box in boxes:
            gaps.append((float(box[0][2]-self.floor),n+'/table'))
            for m,a,b,r in caps[:5]:gaps.append((capsule_box_lower(a,b,r,box),m+'/'+n))
        if held is not None:
            T=frames(q)[-1]; size=[2*held.radius,2*held.radius,held.height]
            # Approximate piece centre at TCP; actual held offset still unknown.
            carried=box_bounds(T,[0,0,0] if held_center_local is None else held_center_local,size);gaps.append((float(carried[0][2]-self.floor),'held/table'))
            for m,a,b,r in caps[:5]:gaps.append((capsule_box_lower(a,b,r,carried),m+'/held'))
        for p in self.pieces:
            if held is not None and p.cell==held.cell:continue
            x,y=p.xy;r=p.radius
            ob=(np.array([x-r,y-r,self.floor]),np.array([x+r,y+r,self.floor+p.height]))
            for n,box in boxes:
                if allow_finger_contact and p.cell==target and n.startswith('finger_'):continue
                gaps.append((box_gap(box,ob),n+'/piece_'+p.cell))
            for m,a,b,r0 in caps[2:]:gaps.append((capsule_box_lower(a,b,r0,ob),m+'/piece_'+p.cell))
            if held is not None:gaps.append((box_gap(carried,ob),'held/piece_'+p.cell))
        gap,pair=min(gaps,key=lambda x:x[0]);return float(gap),pair

    def diagnose(self,qs,**kwargs):
        gap,pair=min((self.check(q,**kwargs) for q in qs),key=lambda x:x[0])
        return {'estimated_gap_mm':round(gap*1000,3),'closest_pair':pair,
                'possible_overlap':gap<=0,'motion_authorized':False,'real_collision_validated':False}


def supported_piece_center_hypothesis(pose, table_z, height, xy):
    """Hypothesis only: a standing piece rests on nominal plane at taught pose.
    This is not a measurement of TCP-to-piece transform; never used for authorization.
    """
    p=vec(pose); center=np.array([*xy,float(table_z)+float(height)/2])
    if not np.isfinite(center).all() or not 0<float(height)<=.1:raise ValueError('Invalid supported piece hypothesis')
    return Rotation.from_rotvec(p[3:]).as_matrix().T@(center-p[:3])
