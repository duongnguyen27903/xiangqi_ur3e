"""Stationary real-device evidence only. Never opens RTDEControl or writes gripper registers."""
from datetime import datetime, timezone
from uuid import uuid4
import numpy as np
from robot_controller import test_a0_motion as motion
from robot_controller.grasp_verification import classify
from vision.fixed_camera import atomic_json
from vision.contact_reference import contact_z_mm
from vision.project_datum import project_datum


def capture(pick_place, gripper, hover, phase):
    if phase not in ('pick', 'place'):
        raise ValueError('Invalid phase')
    if gripper.uncertain or not gripper.config or gripper.config[0]!='hardware':
        raise ValueError('Cần phiên SUSGRIP thật ổn định; chỉ đọc, không gửi lệnh.')
    reg,key=pick_place.context()
    data=pick_place.load()
    if phase not in data.get('samples',{}):
        raise ValueError('Chưa có mẫu tương ứng.')
    ip=key['robot_ip']
    gripper.stationary()
    with hover.receive(ip) as rr:
        p,q,_=motion.state(rr,True)
        feedback=gripper.inspect()
        p2,q2,_=motion.state(rr,True)
        status=hover.robot_snapshot(rr)
    # Same existing stationarity / arrival checks, not a motion permit.
    if np.max(np.abs(q2-q))>.005 or not motion.arrived(p2,p):
        raise RuntimeError('Robot thay đổi pose trong lúc đọc; không ghi mẫu đồng bộ.')
    result=classify(data,feedback,phase)
    ref=reg['measured_contact_reference']
    local=contact_z_mm(ref,p2[:2]*1000)
    record={'recorded_utc':datetime.now(timezone.utc).isoformat(),
            'source':'live_stationary_read_only','phase':phase,'registration_id':key['registration_id'],
            'robot_ip':ip,'expected_tcp_offset_m_rad':key['expected_tcp_offset_m_rad'],
            'active_tcp_verified_by_this_read':False,'tcp_m_rad':p2.tolist(),'q_rad':q2.tolist(),
            'robot_status':status,'feedback':feedback,'evidence':result,
            'project_datum':project_datum(),
            'tcp_delta_from_project_mm':float(p2[2]*1000-project_datum()['tcp_contact_reference_z_mm']),
            'reference_z_min_mm':ref['reference_z_mm'],'local_contact_estimate_mm':local,
            'tcp_delta_from_min_mm':float(p2[2]*1000-ref['reference_z_mm']),
            'tcp_delta_from_local_mm':float(p2[2]*1000-local),
            'motion_command_attempted':False,'gripper_actuated':False,'motion_authorized':False,
            'real_collision_validated':False,
            'note':'Sequential stationary reads, not time-synchronised telemetry. Local contact fit may be extrapolated. Actual piece identity, retention, and physical contact not proven.'}
    path=pick_place.directory/'live_evidence'/f'{phase}_{uuid4().hex}.json'
    record['record_path']=str(path)
    atomic_json(path,record)
    return record
