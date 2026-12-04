"""Pre-registration physical P hover using the same reviewed native planner.
No assumed A0 mapping or reuse of mismatched fitted-grid IK results.
"""
import math
import numpy as np
from vision.base_registration import fingerprint
from robot_controller.adaptive_board_test import AdaptiveBoardTest, motion, atomic_json
from robot_controller.offline_planner import ProxyModel

class AdaptiveCornerTest(AdaptiveBoardTest):
    def __init__(self,registration,hover):
        super().__init__(registration,hover)
        self.directory=hover.directory

    def image_lock(self):
        try:return self.reg.identity()
        except ValueError:return None

    def identity(self):
        return fingerprint({'dataset':self.reg.dataset(),'image_lock':self.image_lock(),
                            'board_settings':self.reg.board_settings()})

    def physical_poses(self):
        data=self.reg.dataset()
        poses={}
        for name in ('P1','P2','P3','P4'):
            p=motion.vec(data['poses'][name]).copy();p[:3]/=1000
            poses[name]=p
        return poses

    def target(self,cell,clearance):
        p=self.physical_poses()[cell].copy();h=float(clearance)
        b=self.reg.board_settings()
        if not math.isfinite(h) or h<=b['piece_height_mm']:
            raise ValueError('Cộng Z phải cao hơn chiều cao quân.')
        p[2]+=h/1000
        if p[2]*1000<=b['contact_z_mm']+b['piece_height_mm']:
            raise ValueError('Pose thấp hơn mặt trên quân danh định.')
        return p,self.identity()

    def planning_context(self,cell,expected,ip):
        poses=self.physical_poses();p=poses[cell];b=self.reg.board_settings()
        # Keep the measured P-specific datum for all candidate heights, while
        # screening the physical table at the same nominal plane as grid planning.
        if not np.allclose(expected,[0,0,.175,0,0,0],rtol=0,atol=1e-6):
            raise ValueError('TCP differs from nominal collision proxy')
        # These are IK search hints only, never executed without native checks.
        # No assumptions about which physical P maps to A0 before binding.
        seed_degs=[[0,-90,90,-90,-90,0],[0,-90,-90,-90,90,0],
                   [90,-90,90,-90,-90,0],[-90,-90,-90,-90,90,0]]
        survey={'seeds':[{'q_rad':np.deg2rad(x).tolist()} for x in seed_degs]}
        model=ProxyModel(b['contact_z_mm']/1000,b['piece_height_mm']/1000)
        # Exclude any sampled low hover that would put the TCP at/below piece top.
        from robot_controller.adaptive_motion import HEIGHTS
        nodes={(cell,h):[] for h in HEIGHTS if p[2]*1000+h<=b['contact_z_mm']+b['piece_height_mm']}
        return self.identity(),poses,{'contact_z_mm':float(p[2]*1000),'piece_height_mm':max(b['piece_height_mm'],b['piece_height_mm']+b['contact_z_mm']-p[2]*1000)},survey,nodes,'live_native_raw_P',model

    def plan(self,cell,clearance,speed,home=False,destination=None,joint_speed=.15):
        # P confirmation is a single hover, not a game cycle or Home action.
        if home or destination is not None:raise ValueError('Physical P single-point hover only')
        self.hover.last_reached=None
        result=super().plan(cell,clearance,speed,joint_speed=joint_speed)
        result['candidate']=cell
        result['height_reference']='measured_P_Z'
        if result.get('planned_route') is not None:
            result['raw_pose_m_rad']=self.physical_poses()[cell].tolist()
        return result

    def execute_reviewed(self,token,confirmed):
        result=super().execute_reviewed(token,confirmed)
        if result.get('reached') and self.last:
            self.hover.last_reached=None
            result['candidate']=result['cell'];result['binding_saved']=False
            atomic_json(self.directory/'candidate_result.json',result)
        return result

    def confirm_corner(self,cell,requested):
        last=self.last
        if not last or last['cell']!=cell or last['requested_z_add_mm']!=float(requested):
            raise ValueError('Chưa chạy thành công tuyến P đang chọn.')
        if last['registration_id']!=self.identity() or self.image_lock() is None:
            raise ValueError('Khóa ONNX / pose P đã thay đổi hoặc chưa khóa.')
        ip=self.hover.direct_config_status()['robot_ip']
        with self.hover.receive(ip) as rr:
            pos,q,_=motion.state(rr,True)
            if not motion.arrived(pos,np.array(last['target_m_rad'])) or np.max(abs(q-np.array(last['actual_q_rad'])))>.02:
                raise ValueError('Robot không còn ở P đã thử; lập tuyến lại.')
        data,files=self.reg.bind(cell,True,allow_saved_lock=True)
        self.clear()
        return data,files
