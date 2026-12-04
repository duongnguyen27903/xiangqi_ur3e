"""Single-owner, supervised game bridge. Network messages never start motion.

A trusted in-process commissioned authority is mandatory. The camera snapshot
is game evidence, not a safety sensor or a replacement for route verification.
"""
from copy import deepcopy
import json
import threading
import time
from urllib.parse import urlparse

import websocket
import yaml
from robot_controller.game_cycle import decode_move

PROTOCOL = 'supervised-cycle-v1'


class FullBoardConsensus:
    """Require consecutive identical complete observations, not per-cell fusion."""
    def __init__(self, count=4):
        self.count = max(3, int(count))
        self.reset()

    def reset(self):
        self.board = None
        self.n = 0
        self.timestamp = 0
        self.last_sent = 0
        self.yolo_timestamp = 0
        self.yolo_note = "Chưa đối chiếu YOLO."

    def observe(self, board, timestamp):
        if (len(board) != 10 or any(len(row) != 9 or 'UNKNOWN' in row for row in board)):
            self.reset()
            return False
        if board != self.board or timestamp <= self.timestamp or timestamp - self.timestamp > 4000:
            self.board, self.n = deepcopy(board), 0
            self.yolo_timestamp = 0
        self.n += 1
        self.timestamp = timestamp
        return self.n >= self.count

    def fresh(self):
        if self.n >= self.count and 0 <= int(time.time()*1000) - self.yolo_timestamp <= 5000:
            return deepcopy(self.board), self.yolo_timestamp
        return None, 0


class SupervisedGameBridge:
    def __init__(self, url, cycle, consensus, reset_vision):
        parsed = urlparse(url)
        if parsed.scheme != 'ws' or parsed.hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('Game hardware bridge requires local WebSocket')
        self.url, self.cycle = url, cycle
        self.consensus, self.reset_vision = consensus, reset_vision
        self.lock = threading.RLock()
        self.ws = None
        self.state = None
        self.pending = None
        self.armed = False
        self.active = False
        self.cancel = threading.Event()
        self.halt = threading.Event()
        self.last = 'Chưa kết nối game.'
        self.thread = None
        self.serial = 0

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name='supervised-game-bridge')
        self.thread.start()

    def send(self, data):
        with self.lock:
            if self.ws is None:
                return False
            try:
                self.ws.send(json.dumps(data, ensure_ascii=False)); return True
            except Exception:
                self.cancel.set(); self.armed = False; return False

    def blockers(self):
        pp = self.cycle.pp
        reasons = []
        if self.cycle.authority is None:
            reasons.append('Thiếu commissioned route authority cho robot mang quân.')
        try:
            safety = yaml.safe_load((pp.reg.root/'config/ur3e_real.yaml').read_text(encoding='utf-8'))['safety']
            if any(safety.get(k) is not True for k in ('enable_motion','tcp_payload_verified','collision_review_verified')):
                reasons.append('Chưa nghiệm thu và cấp quyền motion/TCP-payload/collision trong cấu hình robot.')
            reg, key = pp.context()
            taught = pp.load()
            if set(taught.get('samples', {})) != {'pick','place'}:
                reasons.append('Chưa có đủ mẫu gắp và đặt cùng registration.')
            if not reg.get('live_camera_check'):
                reasons.append('Camera lock chưa được xác nhận trực tiếp.')
            top = pp.reg.piece_preview([], 'A0', 'A1')
            if (top.get('mapping_mode') != 'piece_top_plane' or not top.get('top_check_complete') or max(top.get('top_check_errors_mm',{}).values(), default=999) > 3):
                reasons.append('Chưa kiểm chứng ánh xạ mặt trên quân YOLO (E4/B7/I1).')
        except Exception as exc:
            reasons.append(str(exc))
        if not pp.grip.config or pp.grip.config[0] != 'hardware' or pp.grip.uncertain:
            reasons.append('Chưa có phiên SUSGRIP thật ổn định.')
        return reasons

    def readiness(self):
        # Do not acquire work_lock while a supervised cycle is executing.
        with self.lock:
            if self.active:
                return
        if not self.cycle.work_lock.acquire(blocking=False):
            return
        try:
            reasons = self.blockers()
            ready = not reasons
            if ready:
                # Read actual devices; no RTDEControl or gripper writes.
                try:
                    self.cycle.pp.grip.stationary()
                    info = self.cycle.pp.grip.inspect()
                    if not (info['verified'] and info['normal_mode'] and info['status']['ready'] and not info['status']['moving'] and not info['status']['emcy'] and info['status']['error'] == 0):
                        raise RuntimeError('SUSGRIP chưa READY.')
                except Exception as exc:
                    reasons.append(str(exc)); ready = False
            with self.lock:
                self.send({'type':'ROBOT_READY','protocol':PROTOCOL,'ready':ready,'connected':True,
                           'armed':self.armed,'backend':'supervised HardwareCycle','reasons':reasons,
                           'capabilities':{'rtde_motion_control':ready,'gripper_control':ready,'pick_place':ready}})
        finally:
            self.cycle.work_lock.release()

    def _open(self, ws):
        with self.lock:
            self.ws = ws; self.serial += 1; self.state = None; self.armed = False
            self.cancel.set(); self.pending = None
            self.send({'type':'HELLO','role':'robot','client':PROTOCOL})

    def _close(self, ws, *_):
        with self.lock:
            if self.ws is not ws: return
            self.ws = None; self.armed = False; self.cancel.set(); self.pending = None
            self.last = 'Mất WebSocket; kiểm tra robot trực tiếp. Không tự chạy lại.'

    def _message(self, ws, raw):
        try:
            data = json.loads(raw)
            kind = data.get('type')
            if kind == 'WELCOME':
                with self.lock: self.state = data.get('state')
                self.readiness()
            elif kind == 'BOARD_STATE':
                with self.lock: self.state = data
            elif kind == 'ARM_ROBOT_CONTROLLER':
                # ARM is a game-session permission only, not opening RTDEControl.
                with self.cycle.work_lock:
                    reasons = self.blockers()
                    with self.lock:
                        if reasons or self.active or self.ws is not ws:
                            self.send({'type':'ROBOT_ARM_FAILED','message':'; '.join(reasons) or 'Bridge busy/disconnected'})
                        else:
                            self.cancel.clear(); self.armed = True
                            self.send({'type':'ROBOT_ARMED','armed':True})
            elif kind in ('DISARM_ROBOT_CONTROLLER','STOP_ROBOT_MOTION'):
                with self.lock:
                    self.cancel.set(); self.armed = False; self.pending = None
                    if not self.active:
                        self.send({'type':'ROBOT_DISARMED','armed':False,'message':'Không có chu trình đang chạy; quyền game đã hủy.'})
            elif kind == 'ROBOT_EXECUTE_MOVE':
                with self.lock:
                    if not self.armed or self.active or self.pending is not None or self.cancel.is_set():
                        self.send({'type':'ROBOT_EXECUTION_FAILED','taskId':data.get('taskId'),'status':'FAILED','message':'Bridge chưa ARM hoặc đang bận.'})
                    else:
                        self.pending = deepcopy(data)
                        self.pending['_received_ms'] = int(time.time()*1000)
                        self.last = 'Chờ xác nhận cục bộ đúng mã task.'
                        self.send({'type':'ROBOT_STATUS','taskId':data.get('taskId'),'phase':'AWAITING_LOCAL_CONFIRMATION','message':self.last})
        except Exception as exc:
            with self.lock:
                self.last = str(exc); self.cancel.set(); self.armed = False

    def _run(self):
        def health():
            while not self.halt.wait(3):
                if self.ws is not None: self.readiness()
        threading.Thread(target=health, daemon=True).start()
        while not self.halt.is_set():
            ws = websocket.WebSocketApp(self.url,on_open=self._open,on_message=self._message,on_close=self._close)
            try: ws.run_forever(ping_interval=10,ping_timeout=5)
            finally: self._close(ws)
            self.halt.wait(2)

    def reserved(self):
        with self.lock:
            return self.active or self.armed or self.pending is not None

    def describe(self):
        with self.lock:
            p = deepcopy(self.pending)
            if not p: return self.last, {}
            src, dst = p.get('from',{}), p.get('to',{})
            def cell(pos): return f"{chr(65+pos['r'])}{pos['c']}"
            note = f"Task {p['taskId']} | {cell(src)} → {cell(dst)} | {p['piece']}"
            if p.get('capturedPiece'):
                note += ' | Ăn quân hỗ trợ: khi robot ở Home, lấy riêng quân bị ăn khỏi ô đích; không di chuyển quân nguồn.'
            return note, {k:v for k,v in p.items() if not k.startswith('_')}

    def execute(self, task_id, confirmed, publishing):
        """Explicit local user action; a task cannot be replayed or self-start."""
        if not confirmed or not publishing:
            return 'Cần bật gửi game để có camera và xác nhận giám sát.', {}, False, ''
        with self.cycle.work_lock:
            with self.lock:
                p = deepcopy(self.pending)
                state = deepcopy(self.state or {})
                if not p or p.get('taskId') != str(task_id).strip() or not self.armed or self.active or self.cancel.is_set():
                    return 'Task không còn hợp lệ hoặc mã không khớp.', {}, False, ''
                if (state.get('executionMode') != 'hardware' or state.get('gameStatus') != 'ROBOT_MOVING' or
                    state.get('revision') != p.get('revision') or state.get('board') != p.get('beforeBoard') or
                    state.get('currentTurn') != p.get('robotSide')):
                    return 'Server state chưa khớp task; cập nhật rồi kiểm tra lại.', {}, False, ''
            reasons = self.blockers()
            if reasons: return '; '.join(reasons), {}, False, ''
            try:
                pre = deepcopy(p['beforeBoard'])
                cmd = deepcopy(p)
                if p.get('capturedPiece') is not None:
                    if p.get('operation') != 'CAPTURE_AND_MOVE': raise ValueError('Capture operation mismatch')
                    r,c = p['to']['r'],p['to']['c']
                    if pre[r][c] != p['capturedPiece'] or not p['capturedPiece'].startswith(p['humanSide']+'_'):
                        raise ValueError('Captured piece mismatch')
                    pre[r][c] = None
                    cmd.update(operation='PICK_AND_PLACE',capturedPiece=None)
                src,dst = decode_move(cmd,pre,state['revision'])
                observed,stamp = self.consensus.fresh()
                if observed != pre or stamp <= p['_received_ms']:
                    return 'Chờ camera mới đủ 90 ô khớp bàn trước gắp (nếu ăn quân, chỉ lấy quân bị ăn).', {}, False, ''
            except Exception as exc:
                return str(exc), {}, False, ''
            with self.lock:
                if not self.armed or self.cancel.is_set() or not self.pending or self.pending['taskId'] != p['taskId']:
                    return 'Task đã bị hủy.', {}, False, ''
                self.active = True; self.pending = None; serial = self.serial
            report = {}
            try:
                self.cycle.pp.board.clear()
                self.reset_vision()  # no buffered game evidence during a cycle
                self.send({'type':'ROBOT_STATUS','taskId':p['taskId'],'phase':'EXECUTING','message':'Đang thực hiện chu trình thật có giám sát.'})
                report = self.cycle.run(src,dst,confirmed=True,publishing=False,cancelled=self.cancel.is_set)
                ok = (report.get('status') == 'complete' and report.get('completed') is True and report.get('home_reached') is True and not self.cancel.is_set())
                with self.lock:
                    if serial == self.serial:
                        self.send({'type':'ROBOT_EXECUTION_DONE' if ok else 'ROBOT_EXECUTION_FAILED','taskId':p['taskId'],'revision':p['revision'],'status':'SUCCESS' if ok else 'FAILED','cycleCompleted':ok,'homeReached':report.get('home_reached') is True,'cycleId':report.get('cycle_id'),'message':report.get('error','')})
                self.last = 'Chu trình hoàn tất; chờ ảnh mới xác minh.' if ok else 'Chu trình lỗi/bị chặn; không tự chạy lại.'
            except Exception as exc:
                self.last = str(exc)
                with self.lock:
                    if serial == self.serial: self.send({'type':'ROBOT_EXECUTION_FAILED','taskId':p['taskId'],'status':'FAILED','message':str(exc)})
            finally:
                self.reset_vision()
                with self.lock:
                    self.active = False
                    if self.cancel.is_set() and serial == self.serial:
                        # ACK means session permission revoked, not certified safety.
                        self.send({'type':'ROBOT_DISARMED','armed':False,'message':'Chu trình đã trả về; kiểm tra trạng thái thực tế.'})
            return self.last, report, False, ''
