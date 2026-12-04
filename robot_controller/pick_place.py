"""Supervised grasp teaching and native-query-only pick/place preview.
No motion command or gripper register write is exposed by this module.
Exact taught work poses are never silently lowered/raised to find IK.
"""
import json
import time
from datetime import datetime, timezone
import numpy as np
from vision.fixed_camera import atomic_json, CELLS
from vision.contact_reference import contact_z_mm
from vision.project_datum import project_datum, reference_z_mm
from robot_controller import test_a0_motion as motion, motion_cycle as cycle
from robot_controller.adaptive_motion import NativePlanner, HEIGHTS, RouteRejected
from robot_controller.offline_planner import ProxyModel
from robot_controller.alternative_preview import AlternativePlanner, SearchBudget
from robot_controller.precision_model import PrecisionModel, PROFILE, scene_from_snapshot, Piece, supported_piece_center_hypothesis
from robot_controller.cycle_preview import digest
from robot_controller.piece_spec import PIECE_DIAMETER_MM


class PickPlace:
    def __init__(self, registration, hover, board_test, gripper):
        self.reg, self.hover, self.board, self.grip = registration, hover, board_test, gripper
        self.directory = registration.root / 'calibration_v7/pick_place'
        self.path = self.directory / 'taught.json'

    def context(self):
        reg = self.reg.load()
        cfg = self.hover.direct_config_status()
        return reg, {'registration_id':reg['registration_id'], 'robot_ip':cfg['robot_ip'],
                     'expected_tcp_offset_m_rad':list(cfg['expected_tcp_offset_m_rad'])}

    def load(self):
        _, key = self.context()
        if not self.path.exists(): return {**key, 'samples':{}}
        data = json.loads(self.path.read_text(encoding='utf-8'))
        if any(data.get(k)!=v for k,v in key.items()):
            raise ValueError('Hiệu chuẩn gắp cũ không khớp bàn/TCP/IP. Dạy lại cả hai pose.')
        return data

    def teach(self, role, cell, open_mm, close_mm, confirmed):
        if role not in ('pick','place') or cell not in CELLS or not confirmed:
            raise ValueError('Chọn ô và xác nhận đã kiểm chứng thao tác thực tế, TCP đang đúng.')
        reg,key=self.context()
        if not self.grip.config or self.grip.config[0]!='hardware' or self.grip.uncertain:
            raise ValueError('Kết nối tay gắp thật, đọc trạng thái ổn định trước khi ghi mẫu.')
        self.grip.stationary()
        info=self.grip.inspect()
        if not(info['verified'] and info['normal_mode'] and info['status']['ready']):
            raise ValueError('Tay gắp không sẵn sàng.')
        lo,hi=info['limits_mm']
        from susgrip_control.controller import integer
        op=integer(open_mm,lo,hi,'open'); cl=integer(close_mm,lo,hi,'close')
        if cl>=op: raise ValueError('Vị trí đóng phải nhỏ hơn vị trí mở.')
        s=info['status']; actual=s['position_mm']
        if role=='pick':
            if not cl<=actual<op: raise ValueError('Độ mở thực không phù hợp mẫu đóng giữ quân.')
        elif abs(actual-op)>1:
            raise ValueError('Mẫu đặt phải ở trạng thái đã mở đến vị trí mở đã chọn.')
        # The controller is not opened here. Active TCP must be confirmed on Pendant;
        # it is checked natively during preview, not silently set.
        with self.hover.receive(key['robot_ip']) as rr:
            p,q,_=motion.state(rr,True)
        ref=motion.vec(next(x['reference_tcp_pose_m_rad'] for x in reg['cells'] if x['cell']==cell))
        offset=(p[:3]-ref[:3])*1000
        # Do not propagate a wrongly labelled point across the board.
        if np.linalg.norm(offset[:2])>min(reg['step_col_mm'],reg['step_row_mm'])/2:
            raise ValueError('TCP gần giao điểm khác. Kiểm tra lại ô được chọn.')
        try: data=self.load()
        except ValueError: data={**key,'samples':{}}
        device={'connection':info['connection'],'firmware':list(info['firmware']), 'offset_mm':info['offset_mm'],
                'open_mm':op,'close_mm':cl,'speed_mm_s':info['motion']['speed_mm_s'],'force_percent':info['motion']['force_percent']}
        # Changing settings invalidates the other sample. Both must be taught with same configuration.
        if data.get('device')!=device:
            if data.get('samples'):
                stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                atomic_json(self.directory/'history'/f'taught_{stamp}.json',data)
            data={**key,'samples':{}}
        data['device']=device
        data['samples'][role]={'cell':cell,'tcp_m_rad':p.tolist(),'q_rad':q.tolist(),
            'offset_xyz_mm':offset.tolist(),'position_mm':actual,'object_state':s['object_state'],
            'operator_confirmed':True,'below_nominal_contact':bool(offset[2]<0),'recorded_utc':datetime.now(timezone.utc).isoformat()}
        data.update(motion_authorized=False,real_collision_validated=False)
        atomic_json(self.path,data)
        return data

    @staticmethod
    def targets(reg,data,src,dst):
        if src not in CELLS or dst not in CELLS or src==dst: raise ValueError('Chọn hai ô khác nhau.')
        if set(data['samples'])!={'pick','place'}:raise ValueError('Cần ghi đủ pose gắp và đặt.')
        cells={r['cell']:motion.vec(r['reference_tcp_pose_m_rad']) for r in reg['cells']}
        targets=[]
        for role,cell in [('pick',src),('place',dst)]:
            s=data['samples'][role]; p=cells[cell].copy()
            measured=reg.get('measured_contact_reference')
            if measured is not None:
                # Preserve taught absolute Z; transfer only the measured contact slope.
                taught=motion.vec(s['tcp_m_rad'])
                delta=contact_z_mm(measured,p[:2]*1000)-contact_z_mm(measured,cells[s['cell']][:2]*1000)
                p[2]=taught[2]+delta/1000
            else:
                p[2]+=float(s['offset_xyz_mm'][2])/1000
            p[3:]=motion.vec(s['tcp_m_rad'])[3:];targets.append(p)
        return targets

    def preview(self,src,dst,confirmed,snapshot=None,diameter_mm=PIECE_DIAMETER_MM,use_yolo_xy=False):
        if not confirmed: raise ValueError('Xác nhận nguồn có quân, đích trống và robot đã về Home; chỉ lập tuyến.')
        if self.grip.blocks_arm(): raise ValueError('Ngắt phiên tay gắp thật sau khi đã xác nhận rỗng trước khi lập tuyến.')
        reg,key=self.context(); data=self.load(); a,b=self.targets(reg,data,src,dst)
        # A prior empty-tool survey is a seed cache, not a prerequisite for a
        # read-only pick/place query. No change to the actual motion admission path.
        try:
            identity,cells,board,survey,nodes,survey_source,_=self.board.planning_context(src,key['expected_tcp_offset_m_rad'],key['robot_ip'])
            survey_note='matching survey used as IK seeds'
        except RouteRejected as exc:
            identity=reg['registration_id']; cells={r['cell']:r['reference_tcp_pose_m_rad'] for r in reg['cells']}
            board=self.reg.board_settings(); survey={'seeds':[]}; nodes={}; survey_source=None
            survey_note='Native query only; matching survey unavailable: '+str(exc)
        datum=reference_z_mm()
        if identity!=key['registration_id']: raise ValueError('Registration changed')
        diameter_mm=float(diameter_mm)
        if not np.isfinite(diameter_mm) or not 0<diameter_mm<=100:raise ValueError('Đường kính quân không hợp lệ.')
        pieces,scene=scene_from_snapshot(snapshot,identity,diameter_mm,board['piece_height_mm'])
        if snapshot is not None:
            if snapshot.get('source_status')!='unique' or not any(p.cell==src for p in pieces):raise ValueError('YOLO chưa thấy đúng một quân nguồn.')
            if any(p.cell==dst for p in pieces):raise ValueError('Ô đích có quân; chưa hỗ trợ ăn quân.')
        if use_yolo_xy:
            if snapshot is None:raise ValueError('Cần ảnh YOLO mới để hiệu chỉnh XY.')
            a[:2]=next(p.xy for p in pieces if p.cell==src)
        home=self.board.home_q(); preferred,margin=self.board.settings()
        def seeds(cell,h):
            return [np.array(s['q_rad']) for s in data['samples'].values()]+[x.q for x in nodes.get((cell,h),[])]+[np.array(s['q_rad']) for s in survey.get('seeds',[])]
        log={'cell':src,'destination':dst,'stage':'preview','dry_run':True,'motion_authorized':False,
             'motion_command_attempted':False,'gripper_actuated':False,'real_collision_validated':False,
             'pick_pose_m_rad':a.tolist(),'place_pose_m_rad':b.tolist(),'device':data['device'],'attempts':[],
             'registration_id':identity,'taught_digest':digest(data),'piece_diameter_mm':diameter_mm,
             'proxy_review_margin_mm':margin, 'survey_source':survey_source, 'survey_note':survey_note,
             'candidate_transit_reference_z_mm':datum, 'candidate_transit_policy':'project TCP datum + selected height; query only',
             'measured_contact_reference':reg.get('measured_contact_reference'),
             'project_datum':project_datum(),
             'piece_height_mm':board['piece_height_mm'],
             'piece_dimensions_source':'operator measured nominal set; verify variation',
             'work_z_policy':'taught absolute Z + measured P1-P4 slope' if reg.get('measured_contact_reference') is not None else 'legacy flat reference (no measured contact metadata)',
             'legacy_proxy_plane_mm':board['contact_z_mm']+board['piece_height_mm'],
             'notice':'Native IK and estimated empty-tool screening only; low grasp poses and loaded geometry require validation. No execution.',
             'xy_policy':'YOLO snapshot XY preview only' if use_yolo_xy else 'nominal grid center', 'scene':scene,'geometry_profile':PROFILE}
        with self.hover.receive(key['robot_ip']) as rr:
            pos,q,_=motion.state(rr,True)
            if not cycle.at_home(q,home):raise ValueError('Về Home bằng mục Robot trước khi lập tuyến gắp đặt.')
            with self.hover.control(key['robot_ip']) as ctl:
                self.hover.check_tcp(ctl,np.array(key['expected_tcp_offset_m_rad']))
                # Exact low endpoints and vertical paths are checked natively, separately from
                # empty-tool hover proxy. We do not relax proxy floor or authorize contact.
                alternate_deadline=None
                for h in sorted({float(preferred),*[float(x) for x in HEIGHTS if x<=preferred]},reverse=True):
                    z=(datum+h)/1000
                    if z<=max(a[2],b[2],(board['contact_z_mm']+board['piece_height_mm'])/1000):continue
                    for rank in range(3):
                        try:
                            pl=NativePlanner(ctl,pos,q,home,z,ProxyModel(board['contact_z_mm']/1000,board['piece_height_mm']/1000),seeds,margin_mm=margin,joint_rank=rank)
                            ah=a.copy(); ah[2]=z; bh=b.copy(); bh[2]=z
                            pl.joint('approach_source',ah,src,h)
                            # Use same native branch for the descent and retrace to hover.
                            # These segments are visualization only, not empty-tool proxy-certified.
                            def vertical_preview(name,target):
                                nq,qs=pl.linear_samples(pl.pos,target,pl.q)
                                gap,reason=min((pl.model.check(x) for x in qs),key=lambda x:x[0])
                                leg=cycle.Leg(name,'L',target.copy(),nq.copy())
                                leg.samples=qs;leg.start_q=pl.q.copy();leg.start_pose=pl.pos.copy();leg.gap_mm=gap*1000;leg.closest_pair=reason
                                pl.legs.append(leg);pl.q=nq.copy();pl.pos=target.copy()
                            vertical_preview('lower_pick',a); vertical_preview('lift_with_piece',ah)
                            try:pl.linear('transfer_with_piece',bh)
                            except RouteRejected as transfer_error:
                                # Research preview only: same legacy threshold, native joint checks,
                                # exact taught pick/place poses; diagnose carried geometry below.
                                log['attempts'].append({'height_mm':h,'rank':rank,'reason':str(transfer_error),'method':'MoveL'})
                                if alternate_deadline is None:alternate_deadline=time.monotonic()+12.
                                for use_rrt in (False,True):
                                    if time.monotonic()>alternate_deadline:raise SearchBudget('Alternate transfer preview budget exhausted')
                                    alt=AlternativePlanner(ctl,pl.pos,pl.q,home,z,pl.model,seeds,margin_mm=margin,deadline=alternate_deadline,allow_rrt=use_rrt)
                                    alt.legs=list(pl.legs)
                                    try:
                                        alt.transfer_preview('transfer_with_piece',bh,dst,h)
                                        pl=alt;break
                                    except RouteRejected as e:
                                        log['attempts'].append({'height_mm':h,'rank':rank,'reason':str(e),'method':'RRT-Connect' if use_rrt else 'multi-IK joint preview'})
                                else:raise transfer_error
                            vertical_preview('lower_place',b);vertical_preview('lift_empty',bh)
                            NativePlanner.return_home(pl)  # keep existing Home preview and sequence name
                            after,aq,_=motion.state(rr,True)
                            if not motion.arrived(after,pos) or np.max(abs(aq-q))>.005:raise RuntimeError('Robot moved during preview')
                            route=pl.report()
                            # Separate diagnostics per phase. Keep original native/hover route search
                            # and never promote any diagnostic candidate to a runnable plan.
                            held=next((p for p in pieces if p.cell==src),None)
                            if held is None:
                                held=Piece(src,tuple(a[:2]),float(diameter_mm)/2000,board['piece_height_mm']/1000)
                            closed=data['samples']['pick']['position_mm']
                            hypothesis=supported_piece_center_hypothesis(a,board['contact_z_mm']/1000,held.height,held.xy)
                            log['held_center_hypothesis']={'center_tcp_mm':(hypothesis*1000).tolist(),'basis':'Nominal support plane, assumed upright piece and source XY; not measured','validated':False}
                            opened=data['device']['open_mm']
                            for r in route:
                                name=r['name']; carrying=name in ('lift_with_piece','transfer_with_piece','lower_place')
                                released=name in ('lift_empty','home_J')
                                obstacles=list(pieces)
                                if released:
                                    obstacles=[p for p in pieces if p.cell!=src]+[Piece(dst,tuple(b[:2]),held.radius,held.height)]
                                elif not carrying and not any(p.cell==src for p in obstacles):
                                    obstacles.append(held)
                                gm=PrecisionModel(board['contact_z_mm']/1000,board['piece_height_mm']/1000,obstacles,closed if carrying else opened)
                                r['precision_geometry']=gm.diagnose(r['sampled_q_rad'],target=src if name=='lower_pick' else None,allow_finger_contact=name=='lower_pick',held=held if carrying else None)
                                if carrying:
                                    r['held_offset_hypothesis']=gm.diagnose(r['sampled_q_rad'],held=held,held_center_local=hypothesis)
                                if released:
                                    observed=PrecisionModel(board['contact_z_mm']/1000,board['piece_height_mm']/1000,obstacles,data['samples']['place']['position_mm'])
                                    r['observed_release_opening_hypothesis']=observed.diagnose(r['sampled_q_rad'])
                                r['geometry_note']='Diagnostic only; jaw sweep, intentional contact, exact held offset and accessories not validated.'
                            for r in route:
                                r['screening_scope']='native IK + diagnostic proxy only' if r['name'] in ('lower_pick','lift_with_piece','lower_place','lift_empty') else 'native + empty-tool proxy only'
                                r['motion_authorized']=False
                            log.update(stage='preview_ready',transit_z_add_mm=h,transit_tcp_z_mm=z*1000,planned_route=route,
                                alternate_transfer_preview=any(r['type']=='PREVIEW_J_PATH' for r in route),
                                sequence=[{'action':'gripper_open','mm':data['device']['open_mm']},
                                    {'action':'arm_preview','leg':'approach_source'}, {'action':'arm_preview','leg':'lower_pick'},
                                    {'action':'gripper_close','mm':data['device']['close_mm']}, {'action':'operator_verify_grasp'},
                                    {'action':'arm_preview','leg':'lift_with_piece'},{'action':'arm_preview','leg':'transfer_with_piece'},
                                    {'action':'arm_preview','leg':'lower_place'},{'action':'gripper_open','mm':data['device']['open_mm']},
                                    {'action':'operator_verify_release'},{'action':'arm_preview','leg':'lift_empty'},
                                    {'action':'arm_preview','leg':'home_J'},{'action':'camera_verify'}])
                            atomic_json(self.directory/'last_preview.json',log);return log
                        except ValueError as e:log['attempts'].append({'height_mm':h,'rank':rank,'reason':str(e)})
        log.update(stage='no_candidate',error='Không tìm thấy tuyến xem trước với pose gắp/đặt đã dạy; không có lệnh chuyển động.')
        atomic_json(self.directory/'last_preview.json',log);return log
