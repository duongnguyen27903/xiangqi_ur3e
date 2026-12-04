"""Realtime Xiangqi board recognition -> stable BOARD_SNAPSHOT -> Node WebSocket.

Keep the existing project assets beside this file:
  core/chessboard_detector.py
  onnx/pose/4_v6-0301.onnx
  onnx/layout_recognition/nano_v3-0319.onnx
  resources/*.png (optional piece images for the Gradio preview)
"""

import base64
import importlib.util
import inspect
import json
import os
import queue
import threading
import time
from pathlib import Path

import gradio as gr
import cv2
import numpy as np
import yaml
from vision.fixed_camera import FixedCamera, CELLS, FIT, CHECK, CORNERS, grid_pixels, atomic_json, rc, matrix
import websocket
from dotenv import load_dotenv
from core.chessboard_detector import ChessboardDetector
from core.helper_4_kpt import extract_chessboard
from vision.temporal_stabilizer import TemporalBoardStabilizer
from vision.pendant_preview import MAPPINGS
from vision.base_registration import BaseRegistration
from vision.project_datum import reference_z_mm
from vision.a0_focus import highlight_a0, locked_diagram
from vision.dashboard_camera import camera_health, locked_camera_view
from robot_controller.registration_hover import RegistrationHover
from robot_controller.adaptive_board_test import AdaptiveBoardTest, LINEAR_CHOICES, JOINT_CHOICES
from robot_controller.adaptive_corner_test import AdaptiveCornerTest
from robot_controller.live_telemetry import LiveTelemetry
from robot_controller.gripper_session import GripperSession
from robot_controller.pick_place import PickPlace
from robot_controller.hardware_cycle import HardwareCycle
from robot_controller.supervised_game import SupervisedGameBridge, FullBoardConsensus
from robot_controller.piece_spec import PIECE_DIAMETER_MM
from robot_controller.cycle_preflight import review as review_cycle, feedback_after_move
from robot_controller.precision_preview import PrecisionPreview
from robot_controller.cycle_preview import begin as cycle_begin, advance as cycle_advance
from robot_controller.live_grasp_evidence import capture as capture_live_grasp
from robot_controller import test_a0_motion as arm_motion
import atexit
from robot_controller.reachability import ReachabilitySurvey, HEIGHTS
from robot_controller.offline_planner import Planner as OfflinePlanner, report_file
from robot_controller.planner_view import draw_route
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
POSE_MODEL = ROOT / "onnx/pose/4_v6-0301.onnx"
CLASSIFIER_MODEL = ROOT / "onnx/layout_recognition/nano_v3-0319.onnx"
WS_URL = os.getenv("XIANGQI_WS_URL", "ws://127.0.0.1:3000/ws")
STABLE_FRAMES = int(os.getenv("BOARD_STABLE_FRAMES", "4"))

for model_path in (POSE_MODEL, CLASSIFIER_MODEL):
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

print("Loading Xiangqi ONNX models...")
detector = ChessboardDetector(
    pose_model_path=str(POSE_MODEL),
    full_classifier_model_path=str(CLASSIFIER_MODEL),
)
print("Detector ready.")
FIXED_CONFIG = yaml.safe_load((ROOT / "config/camera1_fixed.yaml").read_text(encoding="utf-8"))
fixed = FixedCamera(ROOT / "calibration_v7/board_session.json", FIXED_CONFIG["min_corner_score"], FIXED_CONFIG["max_corner_drift_px"], FIXED_CONFIG["stable_frames"])
work_lock = threading.RLock()
yolo = None
intrinsics = None
if FIXED_CONFIG.get("intrinsics_file"):
    intrinsics = json.loads((ROOT / FIXED_CONFIG["intrinsics_file"]).read_text(encoding="utf-8"))
# Bind a saved lock to the image preprocessing configuration, including calibration contents.
import hashlib
profile_id = hashlib.sha256(json.dumps(intrinsics, sort_keys=True).encode()).hexdigest()
if fixed.data.get("corners") is not None and fixed.data.get("profile_id") != profile_id:
    fixed.data.update(corners=None, image_wh=None, samples={}, top_pixels={}, top_checks={}, board_pixel_checks={})
    fixed.save()
registration = BaseRegistration(ROOT, fixed, profile_id)
hover = RegistrationHover(registration)
board_test = AdaptiveBoardTest(registration,hover)
corner_test = AdaptiveCornerTest(registration,hover)
live_telemetry=LiveTelemetry()
atexit.register(live_telemetry.close)

def check_arm_stationary():
    ip=hover.direct_config_status()['robot_ip']
    if not arm_motion.dashboard(ip,'programState').upper().startswith('STOPPED'):
        raise RuntimeError('Dừng chương trình UR3e trước khi thử tay gắp.')
    with hover.receive(ip) as rr:
        arm_motion.state(rr,True)

gripper=GripperSession(check_arm_stationary)
atexit.register(gripper.close)
pick_place=PickPlace(registration,hover,board_test,gripper)
# A lab integrator may supply this trusted Python module after commissioning.
# Never load a route authority from preview JSON or a dashboard flag.
hardware_cycle=HardwareCycle(pick_place,work_lock)
if (ROOT / 'robot_controller/commissioned_authority.py').is_file():
    authority_path = ROOT / 'robot_controller/commissioned_authority.py'
    authority_spec = importlib.util.spec_from_file_location('_commissioned_authority', authority_path)
    if authority_spec is None or authority_spec.loader is None:
        raise ImportError(f'Cannot load commissioned authority: {authority_path}')
    authority_module = importlib.util.module_from_spec(authority_spec)
    authority_spec.loader.exec_module(authority_module)
    hardware_cycle.authority = authority_module.build_authority(pick_place)
precision_preview=PrecisionPreview(registration,hover,board_test)

reachability = ReachabilitySurvey(registration,hover,board_test)
if fixed.data.get("corners") is None:
    registration.invalidate()


# Detector notation -> shared game notation used by server/public/js/xiangqi.js.
LABEL_TO_CODE = {
    "K": "r_k", "A": "r_a", "B": "r_b", "N": "r_n",
    "R": "r_r", "C": "r_c", "P": "r_p",
    "k": "b_k", "a": "b_a", "b": "b_b", "n": "b_n",
    "r": "b_r", "c": "b_c", "p": "b_p", ".": None,
}
LABEL_TO_CHINESE = {
    ".": "Ô trống", "x": "Bị che khuất",
    "K": "红帅", "A": "红士", "B": "红相", "N": "红马",
    "R": "红车", "C": "红炮", "P": "红兵",
    "k": "黑将", "a": "黑仕", "b": "黑象", "n": "黑傌",
    "r": "黑車", "c": "黑砲", "p": "黑卒",
}
LABEL_TO_IMAGE = {
    "K": "red_K.png", "A": "red_A.png", "B": "red_B.png",
    "N": "red_N.png", "R": "red_R.png", "C": "red_C.png",
    "P": "red_P.png", "k": "black_k.png", "a": "black_a.png",
    "b": "black_b.png", "n": "black_n.png", "r": "black_r.png",
    "c": "black_c.png", "p": "black_p.png",
}
_image_cache = {}


def image_data(filename: str) -> str:
    if filename not in _image_cache:
        path = ROOT / "resources" / filename
        if not path.is_file():
            return ""
        _image_cache[filename] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return _image_cache[filename]


def board_html(labels):
    rows = []
    for row in labels:
        cells = []
        for label in row:
            if label == ".":
                content = ""
            elif label == "x":
                content = '<span style="color:#dc2626;font-weight:bold">UNKNOWN</span>'
            else:
                src = image_data(LABEL_TO_IMAGE.get(label, ""))
                content = f'<img src="{src}" width="48" height="48" style="object-fit:contain">' if src else label
            title = LABEL_TO_CHINESE.get(label, label)
            cells.append(
                '<td title="{}" style="width:52px;height:52px;text-align:center;'
                'border:1px solid #9b825d;background:#f0dfbd">{}</td>'.format(title, content)
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return '<div style="overflow:auto"><table style="border-collapse:collapse;margin:auto">{}</table></div>'.format("".join(rows))


def parse_detector_output(labels_text: str):
    lines = ["".join(line.split()) for line in labels_text.strip().splitlines() if line.strip()]
    labels = [list(line) for line in lines]
    if len(labels) != 10 or any(len(row) != 9 for row in labels):
        raise ValueError("Kết quả không phải ma trận 10x9; độ dài từng hàng: " + str([len(row) for row in labels]))
    unknown = sorted({char for row in labels for char in row if char not in LABEL_TO_CHINESE})
    if unknown:
        raise ValueError(f"Detector trả về nhãn không xác định: {unknown}")
    board = []
    for row in labels:
        converted = []
        for char in row:
            if char == "x":
                converted.append("UNKNOWN")
            else:
                converted.append(LABEL_TO_CODE[char])
        board.append(converted)
    return labels, board


class WebSocketPublisher:
    """Background, reconnecting publisher. Camera inference never waits for network I/O."""
    def __init__(self, url):
        self.url = url
        self.messages = queue.Queue(maxsize=1)  # latest complete state wins
        self.connected = False
        self.last_error = None
        self.thread = threading.Thread(target=self._run, name="xiangqi-ws-publisher", daemon=True)
        self.thread.start()

    def publish(self, payload):
        try:
            self.messages.put_nowait(payload)
        except queue.Full:
            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass
            try:
                self.messages.put_nowait(payload)
            except queue.Full:
                pass

    def clear(self):
        while True:
            try: self.messages.get_nowait()
            except queue.Empty: break

    def status_text(self):
        if self.connected:
            return f"WebSocket: CONNECTED → {self.url}"
        if self.last_error:
            return f"WebSocket: RECONNECTING ({self.last_error})"
        return f"WebSocket: CONNECTING → {self.url}"

    def _run(self):
        while True:
            conn = None
            try:
                conn = websocket.create_connection(self.url, timeout=3)
                conn.settimeout(0.2)
                conn.send(json.dumps({"type": "HELLO", "role": "camera", "client": "app.py"}))
                self.connected = True
                self.last_error = None
                print(f"[WS] Connected to {self.url}")
                while True:
                    try:
                        payload = self.messages.get(timeout=0.2)
                        conn.send(json.dumps(payload, ensure_ascii=False))
                    except queue.Empty:
                        pass
                    try:
                        # Drain WELCOME / heartbeat messages so the socket remains healthy.
                        conn.recv()
                    except websocket.WebSocketTimeoutException:
                        pass
            except Exception as exc:  # reconnect on server restart / network interruption
                self.connected = False
                self.last_error = str(exc)[:120]
                print("[WS] Disconnected:", self.last_error)
                time.sleep(1.0)
            finally:
                self.connected = False
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass


stabilizer = TemporalBoardStabilizer(
    window_size=int(os.getenv("BOARD_STABLE_WINDOW", "7")),
    min_votes=int(os.getenv("BOARD_STABLE_MIN_VOTES", str(STABLE_FRAMES))),
    min_ratio=float(os.getenv("BOARD_STABLE_MIN_RATIO", "0.55")),
    min_known_cells=int(os.getenv("BOARD_MIN_KNOWN_CELLS", "72")),
    republish_seconds=float(os.getenv("BOARD_REPUBLISH_SECONDS", "4.0")),
)
publisher = WebSocketPublisher(WS_URL)
full_consensus = FullBoardConsensus(STABLE_FRAMES)

def reset_game_vision():
    stabilizer.reset()
    full_consensus.reset()
    publisher.clear()

game_bridge = SupervisedGameBridge(WS_URL, hardware_cycle, full_consensus, reset_game_vision)



def verify_yolo_board(frame, expected):
    """Cross-check full ONNX position using calibrated piece-top detections.
    Reject ambiguous/unknown/out-of-grid detections; no pose or motion emitted.
    """
    global yolo
    try:
        calibration = registration.piece_preview([], 'A0', 'A1')
        if (calibration['mapping_mode'] != 'piece_top_plane' or not calibration['top_check_complete'] or
            max(calibration['top_check_errors_mm'].values(),default=999)>3):
            return False, 'YOLO: cần 4 điểm mặt trên và 3 điểm kiểm chứng.'
        if yolo is None:
            from vision.yolo_detector import YoloPieceDetector
            c=FIXED_CONFIG['yolo']; yolo=YoloPieceDetector(str(ROOT/c['weights']),c['confidence'],c['image_size'],augment=False)
        result=registration.piece_preview(yolo.detect(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)), 'A0','A1')
        seen=[[None]*9 for _ in range(10)]
        if result['unassigned']:
            return False, 'YOLO: còn detection ngoài lưới; kiểm tra bàn và quân bị ăn.'
        for d in result['candidates']:
            col,row=d['grid_col_row']; r,k=rc(d['cell'])
            if d['ambiguous'] or d['piece'] is None or np.hypot(row-r,col-k)>.35 or seen[r][k] is not None:
                return False, 'YOLO: quân/ô chưa rõ hoặc gán trùng.'
            seen[r][k]=d['piece']
        return (True,'YOLO + ONNX khớp toàn bộ bàn.') if seen==expected else (False,'YOLO và ONNX chưa khớp.')
    except Exception as exc:
        return False, 'YOLO chưa xác minh: '+str(exc)


def detect_frame(frame, publish_game=False):
    received_ms = int(time.time()*1000)
    with work_lock:
        # A frame queued before a long motion is not a post-motion observation.
        if int(time.time()*1000) - received_ms > 2000:
            reset_game_vision()
            publish_game = False
        return _detect_frame(frame, publish_game, received_ms)


def _detect_frame(frame, publish_game, received_ms=None):
    received_ms = received_ms or int(time.time()*1000)
    if frame is None:
        fixed.raw=None; fixed.invalidate(); reset_game_vision()
        return None, None, [], "<p>Đang chờ camera...</p>", "", publisher.status_text()
    started = time.perf_counter()
    diagnostic_img = None
    diagnostic_scores = ""
    rectified_preview = None
    geometry_observed = False
    try:
        if intrinsics is not None:
            h,w=frame.shape[:2]
            if intrinsics["image_wh"] != [w,h]: raise ValueError("Intrinsics resolution mismatch")
            frame=cv2.undistort(frame,np.asarray(intrinsics["camera_matrix"],float),np.asarray(intrinsics["dist_coeffs"],float))
        fixed.remember_raw(frame)
        bgr=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
        try:
            corners, corner_scores=detector.pred_keypoints(bgr)
        except Exception:
            # A missing ONNX prediction must not prevent locked preview.
            corners, corner_scores=np.full((4,2),np.nan),np.zeros(4)
        # Keep raw predictions visible even when calibration rejects a frame.
        diagnostic_img = frame.copy()
        points = np.asarray(corners, dtype=float)
        raw_scores = np.asarray(corner_scores, dtype=float).reshape(-1)
        diagnostic_scores = "Score (tham khao) | " + " | ".join(
            f"{cell}={score:.4f}" for cell, score in zip(CORNERS, raw_scores))
        if points.shape == (4, 2) and raw_scores.shape == (4,):
            h, w = frame.shape[:2]
            for cell, uv, score in zip(CORNERS, points, raw_scores):
                if not np.isfinite(uv).all():
                    continue
                u, v = map(int, np.clip(uv, [0, 0], [w-1, h-1]))
                color = (40, 220, 90)
                cv2.circle(diagnostic_img, (u, v), 7, color, 2)
                cv2.putText(diagnostic_img, f"{cell} {score:.3f}",
                            (max(0, min(u+8, w-125)), max(16, min(v-8, h-5))),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
        # Live ONNX is a monitor, not the geometry source after an operator lock.
        has_lock = fixed.data.get("corners") is not None
        try:
            live = fixed.observe(frame, points, raw_scores)
            geometry_observed = True
            live_error = None
        except ValueError as exc:
            live = None
            live_error = str(exc)
        lock_ok = False
        h, w = frame.shape[:2]
        resolution_changed = has_lock and fixed.data.get("image_wh") != [w,h]
        if has_lock and not resolution_changed:
            used_corners = np.asarray(fixed.data["corners"], dtype=float)
            draw_m = matrix(used_corners, frame.shape)
            try:
                fixed.locked()
                lock_ok = True
                lock_note = "LOCK OK / FIXED perspective"
            except ValueError as exc:
                lock_note = "LOCK WARNING / FIXED preview only: " + (live_error or str(exc))
        else:
            if live is None:
                raise ValueError(live_error or "Invalid corner prediction")
            used_corners = points
            draw_m = live
            lock_note = (f"PREVIEW ONLY / Do phan giai cu {fixed.data.get('image_wh')} -> moi {[w,h]}; bam khoa lai"
                         if resolution_changed else "PREVIEW ONLY / Chua khoa 4 goc; co the khoa ngay")
        # Do not publish from a changing or unverified registration. A low-score
        # frame or excessive drift may keep a frozen preview, never unlock it.
        publish_game = bool(publish_game and lock_ok)
        rectified_preview, _, _ = extract_chessboard(frame, used_corners)
        overlay = frame.copy()
        grid_color = (40,230,90) if lock_ok else (255,175,40)
        for cell,uv in zip(CELLS,grid_pixels(draw_m)):
            u,v=map(int,np.round(uv))
            cv2.circle(overlay,(u,v),3,grid_color,-1)
            cv2.putText(overlay,cell,(u+4,v-4),cv2.FONT_HERSHEY_SIMPLEX,.35,grid_color,1,cv2.LINE_AA)
        for cell,uv in zip(CORNERS,used_corners):
            u,v=map(int,uv)
            cv2.circle(overlay,(u,v),6,grid_color,2)
            cv2.putText(overlay,cell,(u+6,v+14),cv2.FONT_HERSHEY_SIMPLEX,.5,grid_color,2)
        # Separate raw ONNX markers, so diagnostic motion cannot be mistaken for grid motion.
        if has_lock and not resolution_changed and points.shape == (4,2):
            for uv in points:
                if np.isfinite(uv).all() and 0<=uv[0]<frame.shape[1] and 0<=uv[1]<frame.shape[0]:
                    cv2.drawMarker(overlay,tuple(np.round(uv).astype(int)),(255,65,65),cv2.MARKER_CROSS,9,1)
        highlight_a0(overlay, used_corners)
        diagnostic_img=overlay
        rectified_img, labels_text, scores = detector.extract_chessboard_and_classifier_layout(frame,used_corners)
        labels, board = parse_detector_output(labels_text)
        frame_known_cells = sum(1 for row in board for cell in row if cell != "UNKNOWN")
        if publish_game:
            strict = full_consensus.observe(board, received_ms)
            stable_result = stabilizer.observe(board)
            if strict and (received_ms-full_consensus.last_sent >= 2000):
                full_consensus.last_sent = received_ms
                ok,note=verify_yolo_board(frame,board)
                full_consensus.yolo_note=note
                full_consensus.yolo_timestamp=received_ms if ok else 0
                publisher.publish({"type":"BOARD_SNAPSHOT","source":"ivcam","sequence":received_ms,"timestamp":received_ms,"stable":True,"hardwareVerified":True,"yoloVerified":ok,"knownCells":90,"board":board})
            elif stable_result is not None and not strict:
                publisher.publish({"type":"BOARD_SNAPSHOT","source":"ivcam","sequence":received_ms,"timestamp":received_ms,"stable":True,"hardwareVerified":False,"knownCells":stable_result["known_cells"],"confidence":stable_result["confidence"],"board":stable_result["board"]})
        else:
            reset_game_vision()
        table = [[LABEL_TO_CHINESE.get(ch, ch) for ch in row] for row in labels]
        elapsed = time.perf_counter()-started
        timing=f"{lock_note} | Nguon khoa: {fixed.data.get('corner_source','cu') if has_lock and not resolution_changed else 'ONNX xem truoc'} | {w}x{h} px | {frame_known_cells}/90 | {elapsed:.2f}s | Game publish: {publish_game}"
        html=board_html(labels)
        if not lock_ok:
            html='<p style="color:#a65b00;font-weight:bold">Chỉ xem trước: chưa khóa góc hoặc kiểm tra góc hiện tại không đạt; không gửi game, không xuất tọa độ Base. Nếu đã khóa và ghép Base, vẫn có thể thử robot theo lưới đã lưu khi camera bị che.</p>'+html
        timing += " | " + diagnostic_scores + " | " + full_consensus.yolo_note + " | Fixed geometry after lock"
        return overlay,rectified_img,table,html,timing,publisher.status_text()
    except Exception as exc:
        # Preserve valid geometry even if the independent piece classifier fails.
        if not geometry_observed: fixed.invalidate()
        reset_game_vision()
        message=f"{type(exc).__name__}: {exc}"
        if diagnostic_scores:
            message += " | " + diagnostic_scores
        return diagnostic_img,rectified_preview,[],"<p>Không có kết quả hợp lệ. Không dùng điểm dự đoán bị từ chối để hiệu chuẩn.</p>",message,publisher.status_text()


def after_lock():
    fixed.data["profile_id"]=profile_id; fixed.save()
    reset_game_vision()
    registration.invalidate()
    corner_test.clear();board_test.clear()
    for folder,names in (("export",("board_coordinates.json","board_coordinates.csv","piece_preview.json")),("pendant_preview",("pendant_preview_90.json","pendant_preview_90.csv"))):
        for name in names:
            path=ROOT / "calibration_v7" / folder / name
            if path.exists(): path.replace(path.with_name(path.name+".backup"))
    return "Đã khóa ảnh. 90 pixel cố định. Bộ 4 pose Pendant gốc vẫn giữ nguyên; xác nhận lại gốc Base.",fixed.report()


def lock_board():
    with work_lock:
        try:
            if game_bridge.reserved(): raise ValueError('DISARM game trước khi khóa lại camera.')
            fixed.freeze(True)
            return after_lock()
        except Exception as e: return str(e),fixed.report()


def capture_pose(cell, confirmed):
    with work_lock:
        try:
            fixed.saved_lock()  # RTDE sampling does not require live image visibility.
            if not confirmed: raise ValueError("Confirm tool datum and active TCP first")
            from rtde_receive import RTDEReceiveInterface
            cfg=yaml.safe_load((ROOT/"config/ur3e_real.yaml").read_text(encoding="utf-8"))
            client=RTDEReceiveInterface(str(cfg["robot"]["ip"]))
            try:
                if not client.isConnected(): raise RuntimeError("Robot is not connected")
                # Read only; reject readings while robot is moving.
                readings=[]
                for _ in range(5):
                    speed=np.asarray(client.getActualTCPSpeed(),float)
                    if speed.shape!=(6,) or not np.isfinite(speed).all() or np.linalg.norm(speed[:3])>0.001 or np.linalg.norm(speed[3:])>0.01:
                        raise ValueError("Robot must be stationary")
                    readings.append(client.getActualTCPPose()); time.sleep(.05)
                arr=np.asarray(readings,float)
                if arr.shape!=(5,6) or not np.isfinite(arr).all() or np.max(np.ptp(arr,axis=0)[:3])>0.0005 or np.max(np.ptp(arr,axis=0)[3:])>0.005: raise ValueError("Unstable RTDE pose")
                pose=np.median(arr,axis=0).tolist()
            finally: client.disconnect()
            fixed.record_pose(cell,pose,confirmed)
            return f"Đã ghi {cell}: {pose} (m/rad). Không cần camera nhìn rõ khi đo. Kiểm chứng ảnh sau khi robot rời bàn.", fixed.report()
        except Exception as e: return str(e), fixed.report()


def record_board_pixel(cell,u,v,confirmed):
    with work_lock:
        try:
            fixed.record_board_pixel(cell,(u,v),confirmed)
            return f"Đã ghi pixel giao điểm {cell}: ({u}, {v})",fixed.report()
        except Exception as e: return str(e),fixed.report()


def record_top(cell,u,v,confirmed):
    with work_lock:
        try:
            if game_bridge.reserved(): raise ValueError('DISARM game trước khi đổi hiệu chuẩn.')
            fixed.record_top(cell,(u,v),confirmed)
            reset_game_vision()
            details=fixed.report()
            if registration.binding.exists():
                try:
                    preview=registration.piece_preview([], 'A0','A1')
                    details['registered_top_plane']={k:preview[k] for k in ('mapping_mode','top_check_errors_mm','top_check_complete')}
                except ValueError as e: details['registered_top_plane']={'error':str(e)}
            return f"Đã ghi pixel mặt trên {cell}: ({u}, {v})",details
        except Exception as e: return str(e),fixed.report()


def raw_snapshot():
    with work_lock:
        try: return fixed.require_fresh()[1]
        except ValueError: return None


def select_pixel(evt: gr.SelectData):
    return evt.index[0],evt.index[1]


def export_board():
    with work_lock:
        try:
            if registration.binding.exists():
                result, paths=registration.export()
                return paths,{k:v for k,v in result.items() if k!='cells'},"Đã xuất tham chiếu ghép 90 điểm / chỉ đọc."
            paths=fixed.export(ROOT/"calibration_v7/export")
            return list(paths),fixed.report(),"Đã xuất 90 giao điểm. Chỉ dùng để kiểm chứng."
        except Exception as e: return [],fixed.report(),str(e)


def inspect_cell(cell):
    with work_lock:
        try:
            if registration.binding.exists(): return registration.cell(cell)
            return next(x for x in fixed.cell_table() if x['cell']==cell)
        except Exception as e: return {"error":str(e)}


def inspect_yolo(src,dst):
    global yolo
    with work_lock:
        try:
            _,frame,_,_=fixed.require_fresh(); fixed.locked()
            if yolo is None:
                from vision.yolo_detector import YoloPieceDetector
                c=FIXED_CONFIG['yolo']; yolo=YoloPieceDetector(str(ROOT/c['weights']),c['confidence'],c['image_size'],augment=False)
            detections=yolo.detect(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            image=frame.copy(); raw=[]
            for d in detections:
                x1,y1,x2,y2=map(int,d.bbox_xyxy); u,v=map(int,d.center_uv)
                cv2.rectangle(image,(x1,y1),(x2,y2),(80,240,100),2); cv2.circle(image,(u,v),4,(255,70,70),-1)
                cv2.putText(image,f"{d.class_name} {d.confidence:.2f}",(x1,max(12,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,(80,240,100),1)
                raw.append({'class':d.class_name,'confidence':d.confidence,'pixel_uv':list(d.center_uv)})
            # Read-only result refers to the validated snapshot captured before inference.
            # work_lock prevents a concurrent re-lock while inference runs.
            result={'motion_authorized':False,'raw_detections':raw,'snapshot_only':True}
            try:
                preview=registration.piece_preview(detections,src,dst,intrinsics=intrinsics)
                result.update(preview)
                for item in preview['candidates']:
                    u,v=map(int,item['pixel_uv'])
                    label=f"{item['cell']} {item['offset_xy_mm']:.1f}mm"
                    if item['ambiguous']: label+=' ?'
                    cv2.putText(image,label,(u+5,v+15),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,220,50),1)
            except Exception as e: result['mapping_blocked']=str(e)
            atomic_json(ROOT/'calibration_v7/export/piece_preview.json',result)
            return image,result
        except Exception as e: return None,{'error':str(e),'motion_authorized':False}



def show_locked_a0():
    with work_lock:
        try:
            registration.identity()
            return locked_camera_view(fixed)
        except Exception as exc:
            return None, str(exc)


def dashboard_camera_status():
    # No additional camera or detector. Do not block the telemetry/UI timer
    # waiting for a long hardware action holding work_lock.
    return camera_health(fixed)


def dashboard_tab(value):
    return gr.Tabs(selected=value)


def registration_status():
    with work_lock:
        try:
            d,_=registration.export()
            summary={k:v for k,v in d.items() if k not in ('cells','measured_poses_mm_rad')}
            return d['mapping']['A0'], f"Đã ghép 90 điểm, Mốc Z dự án {reference_z_mm():.2f} mm (tham chiếu); mô hình cũ {d['contact_z_mm']:.2f} mm. " + ("Ảnh đang hợp lệ." if d['live_camera_check'] else "Chờ ảnh rõ để kiểm tra lại."),summary
        except Exception as e: return None,str(e),{"motion_authorized":False}


def bind_reference(a0, confirmed):
    with work_lock:
        try:
            if game_bridge.reserved(): raise ValueError('DISARM game trước khi ghép tọa độ.')
            d,files=registration.bind(a0,confirmed)
            reset_game_vision()
            return "Đã ghép và lưu 90 giao điểm. Không cần đo lại pose.", {k:v for k,v in d.items() if k not in ('cells','measured_poses_mm_rad')},files
        except Exception as e: return str(e),{"motion_authorized":False},[]


def export_reference():
    with work_lock:
        try:
            d,files=registration.export()
            return "Đã xuất bảng 90 điểm.",{k:v for k,v in d.items() if k not in ('cells','measured_poses_mm_rad')},files
        except Exception as e: return str(e),{"motion_authorized":False},[]


def reference_move(src,dst):
    with work_lock:
        try: return registration.move(src,dst)
        except Exception as e: return {"error":str(e),"motion_authorized":False}


def reference_game_move():
    try:
        with urlopen('http://127.0.0.1:'+os.getenv('PORT','3000')+'/api/state',timeout=2) as response:
            state=json.load(response)
        with work_lock: return registration.game_move(state)
    except Exception as e: return {"error":str(e),"motion_authorized":False}


def corner_frame(result,percent):
    if not result or 'planned_route' not in result:return '<p>Chưa có tuyến P để xem.</p>'
    if not result['planned_route']:return '<p>Robot đã ở pose yêu cầu; không cần chuyển động.</p>'
    try:
        route={'source':result['cell'],'destination':None,'legs':[{'name':l['name'],'preview_q_rad':l['sampled_q_rad']} for l in result['planned_route']]}
        # Draw the four raw corners without assuming a board registration.
        rows=[{'cell':name,'z_add_mm':20,'pose_m_rad':p.tolist()} for name,p in corner_test.physical_poses().items()]
        return draw_route(route,{'rows':rows},percent)
    except Exception:return '<p>Không hiển thị được tuyến P.</p>'


def corner_summary(result):
    if not result:return 'Chọn P và lập tuyến.'
    if result.get('error'):return grid_summary(result)
    if result.get('reached'):return '**Đã đến '+result['cell']+'.** Nếu đúng A0, nhấn xác nhận ánh xạ.'
    if 'planned_route' in result:
        msg=f"**{result['cell']} | Đã lập tuyến.** Z yêu cầu +{result['requested_z_add_mm']:g} mm; Z được chọn +{result['selected_z_add_mm']:g} mm (Base {result['target_m_rad'][2]*1000:.2f} mm); trung chuyển Base {result['transit_z_m']*1000:.2f} mm."
        if result.get('alternate_preview_only'):return msg+' Tuyến thay thế chỉ mô phỏng, chưa được chạy thật.'
        if result.get('speed_preview_only'):return msg+' Tốc độ này chỉ xem trước.'
        return msg+' Kiểm tra tuyến và xác nhận ngay bên dưới.'
    return 'Chưa có tuyến.'


def corner_output(result):
    route=result if 'planned_route' in result else {}
    return corner_summary(result),result,route,corner_frame(route,0),0,False,result.get('plan_id'),gr.update(interactive=bool(result.get('plan_id'))),gr.update(visible=False)


def corner_plan(p,z,speed,joint_speed,publishing):
    with work_lock:
        board_test.clear();corner_test.clear();hover.last_reached=None
        result={'error':'Tắt gửi trạng thái vào game trước khi lập tuyến.'} if publishing else corner_test.plan(p,z,speed,joint_speed=joint_speed)
        return corner_output(result)


def corner_execute(token,ok,publishing):
    with work_lock:
        if publishing or game_bridge.reserved():
            corner_test.clear();result={'error':'Tắt gửi trạng thái vào game và lập tuyến mới.'}
        elif not corner_test.can_review(token) or not ok:
            result=corner_test.execute_reviewed(token,False)
        elif gripper.blocks_arm():
            result=arm_blocked_result(token)
        else:
            board_test.clear();result=corner_test.execute_reviewed(token,ok)
        retained=token if corner_test.can_review(token) else None
        return corner_summary(result),result,False,retained,gr.update(interactive=bool(retained)),gr.update(visible=bool(result.get('reached')))


def reset_corner():
    with work_lock:corner_test.clear();hover.last_reached=None
    return corner_output({})


def confirm_hover(p,z):
    with work_lock:
        try:
            d,files=corner_test.confirm_corner(p,z)
            return 'Đã xác nhận '+p+' là A0; đã lưu 90 giao điểm.', {k:v for k,v in d.items() if k not in ('cells','measured_poses_mm_rad')},files,gr.update(visible=False)
        except Exception as e:
            return str(e),{'motion_authorized':False},[],gr.update(visible=True)


def grid_preview(cell,z):
    with work_lock:
        try: return board_test.preview(cell,z)
        except Exception as e: return {'error':str(e)}


def grid_progress():
    with work_lock:
        try: return board_test.progress()
        except Exception as e: return {'error':str(e)}


def live_robot_read(enabled):
    try:
        ip=hover.direct_config_status()['robot_ip']
        return live_telemetry.read(enabled,ip,reference_z_mm())
    except Exception as e:return None,None,None,None,str(e)


def dashboard_telemetry(enabled):
    z, above, speed, scale, status = live_robot_read(enabled)
    if z is None:
        summary = "**RTDE:** " + ("Chưa có dữ liệu mới" if enabled else "Tắt theo dõi Z")
    else:
        summary = f"**Z Base:** {z:.3f} mm · **Z so với mốc dự án:** {above:.3f} mm · **TCP:** {speed:.4f} m/s · **Scaling:** {scale:.1f}%"
    return z, above, speed, scale, status, summary


def grid_summary(result):
    if not result: return "Chọn giao điểm, rồi lập tuyến."
    if result.get('error'):
        prefix = "**Chưa chạy:** " if not result.get('motion_command_attempted') else "**Đã dừng lượt chạy:** "
        details=list(dict.fromkeys(str(a['reason']) for a in result.get('height_attempts',[]) if a.get('reason')))
        note="\n\n**Nguyên nhân:** " + " · ".join(details[:3]) if details else ""
        if any('tool/plane' in x for x in details):note+="\n\nMô hình trung chuyển đang coi toàn bàn có quân. Dùng tab Gắp đặt → Xem trước Z thấp để chẩn đoán riêng (không chạy thật)."
        if result.get('alternate_error'):
            note+="\n\nTìm đường vòng: "+str(result['alternate_error'])
            extra=list(dict.fromkeys(str(a["reason"]) for a in result.get("alternate_attempts",[]) if a.get("reason")))
            if extra:note+=" · "+extra[-1]
        return prefix + str(result['error']) + note
    if result.get('reached'):
        return "**Đã đến đích.**" + (" Đã về Home." if result.get('home_reached') else "")
    if result.get('planned_route'):
        z=result.get('transit_z_add_mm'); work=result.get('selected_z_add_mm')
        msg=f"**{result.get('cell','')}" + (f" → {result['destination']} → Home" if result.get('destination') else "") + " | Đã lập tuyến.**"
        msg+=f"  Z thao tác: +{work:g} mm · Z trung chuyển: +{z:g} mm (Base {result['transit_z_m']*1000:.2f} mm)."
        if result.get('height_adjusted'):
            msg+=f"\n\nĐã đổi độ cao hover yêu cầu +{result['requested_z_add_mm']:g} → +{work:g} mm; không phải pose gắp/đặt."
        if result.get('alternate_preview_only'):
            gs=[l["precision_geometry"] for l in result["planned_route"] if l.get("precision_geometry")]
            if gs:
                g=min(gs,key=lambda x:x["estimated_gap_mm"])
                msg+=f"\n\nMô hình SUSGRIP tham chiếu: {g['estimated_gap_mm']:.2f} mm ({g['closest_pair']}); chưa đo độ mở thật, chưa xác minh vật cản."
            return msg+"\n\n**Tuyến thay thế chỉ mô phỏng.** Kiểm tra chi tiết hình học SUSGRIP và waypoint; không cấp quyền chạy thật."
        if result.get('speed_preview_only'):return msg+"\n\nTốc độ này chỉ xem trước; chọn mức chạy thử rồi lập lại tuyến."
        return msg+"\n\nKiểm tra hình và khoảng hở thực tế, rồi đánh dấu xác nhận để chạy."
    return "Chưa có tuyến."


def grid_plan_output(result):
    # The preview has a separate state; execution results never overwrite it.
    route=result if result.get('planned_route') else {}
    token=result.get('plan_id')
    return grid_summary(result),result,route,grid_route_frame(route,0),0,False,gr.update(visible=False),token,gr.update(interactive=bool(token))


def grid_run(cell,z,speed,joint_speed,publishing,home=False):
    with work_lock:
        hover.last_reached=None
        corner_test.clear()
        board_test.clear()
        if publishing: result={'error':'Tắt gửi trạng thái vào game trước khi lập tuyến.'}
        else: result=board_test.plan(cell,z,speed,home=home,joint_speed=joint_speed)
        return grid_plan_output(result)


def grid_home(cell,z,speed,joint_speed,publishing): return grid_run(cell,z,speed,joint_speed,publishing,True)


def grid_cycle(cell,dest,z,speed,joint_speed,publishing):
    with work_lock:
        hover.last_reached=None
        corner_test.clear()
        board_test.clear()
        if publishing: result={'error':'Tắt gửi trạng thái vào game trước khi lập tuyến.'}
        else: result=board_test.plan(cell,z,speed,destination=dest,joint_speed=joint_speed)
        return grid_plan_output(result)


def arm_access_status():
    # Pure session-state inspection: no RTDE/Modbus commands.
    with work_lock:
        if gripper.blocks_arm():
            return "**Cánh tay đang bị khóa bởi phiên tay gắp thật.** Kiểm tra tay gắp rỗng, đứng yên, rồi ngắt phiên ở tab 04 · Tay gắp hoặc ngay bên dưới tab Robot."
        return "**Quyền điều khiển cánh tay: không bị phiên tay gắp khóa.** Vẫn cần tuyến hợp lệ và xác nhận trước khi chạy."


def arm_blocked_result(token):
    return {'stage':'gripper_interlock','error':'Phiên tay gắp thật đang khóa cánh tay. Kiểm tra tay gắp rỗng, đứng yên rồi trả quyền điều khiển. Tuyến vẫn được giữ nếu chưa có thay đổi.', 'plan_id':token,'reached':False,'motion_command_attempted':False,'motion_accepted':False}


def grid_execute(token,ok,publishing):
    with work_lock:
        if publishing or game_bridge.reserved():
            board_test.clear(); result={'error':'Tắt gửi trạng thái vào game và lập tuyến mới.','reached':False,'motion_command_attempted':False}
        elif not board_test.can_review(token) or not ok:
            result=board_test.execute_reviewed(token,False)
        elif gripper.blocks_arm():
            result=arm_blocked_result(token)
        else:
            corner_test.clear();result=board_test.execute_reviewed(token,ok)
        retained=token if board_test.can_review(token) else None
        return grid_summary(result),result,False,gr.update(visible=bool(result.get('reached')) and result.get('cell')!='HOME' and not result.get('destination')),retained,gr.update(interactive=bool(retained))


def grid_route_frame(result,percent):
    if not result or not result.get('planned_route'):return '<p>Chưa có tuyến để xem.</p>'
    try:
        # Display only: the server-side plan object, not this JSON, authorizes reviewed execution.
        r={'source':result['cell'],'destination':result.get('destination'),'legs':[]}
        for leg in result['planned_route']:
            r['legs'].append({'name':leg['name'],'preview_q_rad':leg['sampled_q_rad']})
        rows=[{'cell':c['cell'],'z_add_mm':20,'pose_m_rad':c['reference_tcp_pose_m_rad']} for c in registration.load()['cells']]
        return draw_route(r,{'rows':rows},percent)
    except Exception as e:return '<p>Không hiển thị được tuyến.</p>'


def grid_verify(cell):
    with work_lock:
        try: return board_test.verify(cell),gr.update(visible=False)
        except Exception as e: return {'error':str(e)},gr.update(visible=False)


def reset_grid():
    with work_lock: board_test.clear()
    return grid_plan_output({})


def reach_view(height,cell):
    with work_lock:
        try:
            data=reachability.load(); table,detail=reachability.render(data,height,cell)
            return table,detail,reachability.summary(data),[str(reachability.report_path),str(reachability.csv_path)]
        except Exception as e: return "",{}, {'error':str(e)},[]


def reach_scan(height,cell,publishing,progress=gr.Progress()):
    with work_lock:
        if publishing: return "",{}, {'error':'Tắt gửi trạng thái vào game trước khi khảo sát.'},[]
        try:
            data=reachability.run(lambda n,total:progress(n/total,desc=f"Đang truy vấn {n}/{total} pose (không chuyển động)"))
            table,detail=reachability.render(data,height,cell)
            return table,detail,reachability.summary(data),[str(reachability.report_path),str(reachability.csv_path)]
        except Exception as e: return "",{}, {'error':str(e)},[]


def reach_mark(height,cell,note):
    with work_lock:
        try:
            reachability.mark(cell,note)
            return reach_view(height,cell)
        except Exception as e: return "",{}, {'error':str(e)},[]


def offline_data():
    # Offline only: use the live survey if present and bound to current registration.
    if reachability.report_path.exists():
        return reachability.load(), "current_registration_survey"
    raise ValueError("Chưa có khảo sát hiện tại. Sau khi cập nhật P, xác nhận A0 và khảo sát 540 pose tự động; không dùng dữ liệu mẫu cũ.")


def preview_plan(source, dest, work_h, extra):
    try:
        data, origin = offline_data()
        p = OfflinePlanner(data, home=board_test.home_q())
        report = p.plan(source, None if dest == "Chỉ thử một điểm" else dest, int(work_h), bool(extra))
        report['data_source'] = origin
        return report, draw_route(report,data,0), report, 0
    except Exception as e:
        report={'error':str(e),'motion_authorized':False,'motion_command_attempted':False}
        return report,"<p>Không tạo được bản xem trước.</p>",report,0


def preview_frame(report,percent):
    try:
        data,origin=offline_data()
        if report.get('registration_id')!=data['registration_id'] or report.get('data_source')!=origin:
            return '<p>Dữ liệu đã đổi. Lập lại tuyến.</p>'
        return draw_route(report,data,percent)
    except Exception:
        return '<p>Không có bản xem trước hợp lệ.</p>'


def preview_coverage(work_h,progress=gr.Progress()):
    try:
        data,origin=offline_data()
        p=OfflinePlanner(data,home=board_test.home_q())
        result=p.route_coverage(int(work_h),lambda n,total:progress(n/total,desc=f"Mô phỏng {n}/{total} giao điểm"))
        result['data_source']=origin
        path=ROOT/'calibration_v7/planner/preview_coverage.json'
        atomic_json(path,result)
        rows=[[r['source'],r['status'],r['transit_z_add_mm'],r['min_proxy_gap_mm'],r['closest_proxy_pair']] for r in result['rows']]
        return rows,{k:v for k,v in result.items() if k!='rows'},str(path)
    except Exception as e:
        return [],{'error':str(e),'motion_authorized':False},None


def grip_action(action,*args):
    with work_lock:
        try:
            if action != 'read' and game_bridge.reserved(): raise RuntimeError('DISARM game trước khi thao tác tay gắp thủ công.')
            if action=='connect':
                info=gripper.connect(*args)
            elif action=='read': info=gripper.inspect()
            elif action=='disconnect': info=gripper.disconnect(*args)
            elif action=='move':
                board_test.clear();corner_test.clear();hover.last_reached=None
                target,confirmed,override_speed,speed,override_force,force,publishing,mode,port,slave,baud=args
                if gripper.config != (mode,str(port).strip(),slave,baud):
                    raise RuntimeError('Cấu hình trên giao diện khác phiên đã kết nối. Đọc trạng thái hoặc ngắt phiên rồi kết nối lại.')
                info=gripper.move(target,confirmed=confirmed,speed=speed if override_speed else None,force=force if override_force else None,publishing=publishing)
                evidence=feedback_after_move(pick_place,info,target)
                if evidence is not None:info['grasp_evidence']=evidence
            else: raise ValueError('Unknown gripper action')
            status=info.get('status',{}); connection=info.get('connection')
            if not connection: return 'Đã ngắt kết nối (không phải lệnh dừng).',None,'--',info
            label='THẬT' if connection[0]=='hardware' else 'MÔ PHỎNG'
            firmware='.'.join(map(str,info['firmware'][:3]))
            note=f"{label} | {connection[1]} / ID {connection[2]} | FW {firmware} | {info.get('outcome') or 'Đã đọc'}"
            note+=' | Sẵn sàng' if status.get('ready') else ' | Chưa sẵn sàng'
            note+=f" | Phạm vi danh định: {info['limits_mm'][0]}–{info['limits_mm'][1]} mm"
            if info.get('outcome') in ('contact','full_force'):note+=' | Tiếp xúc/lực đạt, chưa xác nhận giữ đúng quân.'
            if 'grasp_evidence' in info:note+=' | '+info['grasp_evidence']['classification']
            return note,status.get('position_mm'),status.get('object_state','--'),info
        except Exception as e:
            return 'Lỗi: '+str(e)+' | Không tự thử lại. Nếu lệnh đã gửi, không suy ra đã dừng.',None,'--',{'error':str(e),'arm_blocked':gripper.blocks_arm(),'grasp_verified':False}


def release_arm_access(confirmed_empty):
    with work_lock:
        if gripper.config is None and not gripper.blocks_arm():
            info=('Đã ngắt kết nối.',None,'--',{'arm_blocked':False})
        else:
            info=grip_action('disconnect',confirmed_empty)
        return (info[0],*info,False,False,False,arm_access_status())


def grasp_summary(data):
    if data.get('error'):return '**Chưa hoàn tất:** '+str(data['error'])
    samples=data.get('samples',{})
    lines=[]
    for role,label in [('pick','Gắp'),('place','Đặt')]:
        sample=samples.get(role)
        lines.append(f"**{label}:** ô {sample['cell']} · Z Base {sample['tcp_m_rad'][2]*1000:.3f} mm · độ mở thực {sample['position_mm']} mm" if sample else f"**{label}:** chưa lưu")
    return '  \n'.join(lines)+('\n\nĐã đủ hai mẫu; chỉ dùng để lập tuyến thử.' if len(samples)==2 else '')


def read_grasp():
    with work_lock:
        try: data=pick_place.load()
        except Exception as e:data={'error':str(e)}
        return grasp_summary(data),data


def teach_grasp(role,cell,op,cl,ok,publishing):
    with work_lock:
        board_test.clear();corner_test.clear()
        try:
            if publishing or game_bridge.reserved():raise ValueError('DISARM và tắt gửi game trước khi ghi mẫu.')
            data=pick_place.teach(role,cell,op,cl,ok)
        except Exception as e:data={'error':str(e)}
        return grasp_summary(data),data,False


def read_teach_defaults():
    with work_lock:
        try:
            d=pick_place.load().get('device',{})
            return d.get('open_mm',GRASP_DEFAULTS['open_mm']),d.get('close_mm',GRASP_DEFAULTS['close_mm'])
        except Exception:return GRASP_DEFAULTS['open_mm'],GRASP_DEFAULTS['close_mm']


def read_grasp_evidence(phase):
    with work_lock:
        try:
            record=capture_live_grasp(pick_place,gripper,hover,phase)
            result=record['evidence']
            return f"**{result['classification']}** · Z Base {record['tcp_m_rad'][2]*1000:.3f} mm · Đã lưu phản hồi thật và pose khi đứng yên (chỉ đọc). {result['reason']}", record
        except Exception as e:return 'Không đọc được: '+str(e),{'error':str(e),'motion_authorized':False}


def cycle_reset():
    return {},'Chưa bắt đầu mô phỏng.',[],{}


def cycle_ui(action,plan,state,scenario,source):
    # Offline state transitions only. No connection, controller or driver writes.
    with work_lock:
        try:
            if source=='fixture':
                # Historical fixture is explicitly isolated from live calibration; never executes.
                from robot_controller.cycle_preview import digest
                folder=ROOT/'tests/fixtures/v727'
                taught=json.loads((folder/'taught.json').read_text(encoding='utf-8'))
                plan=json.loads((folder/'last_preview.json').read_text(encoding='utf-8'))
                plan.update(registration_id=taught['registration_id'],taught_digest=digest(taught))
            elif source=='current':taught=pick_place.load()
            else:raise ValueError('Nguồn mô phỏng không hợp lệ.')
            if action=='start':
                state=cycle_begin(plan,taught,scenario);state['source_mode']=source
            else:
                if state.get('source_mode')!=source or state.get('scenario')!=scenario:raise ValueError('Đã đổi nguồn/kịch bản; bắt đầu lại.')
                state=cycle_advance(state,plan,taught)
            atomic_json(pick_place.directory/'last_cycle_simulation.json',state)
            rows=[[x['step'],x['action'],x.get('leg',str(x.get('mm',''))),x['result']] for x in state['history']]
            msg=f"**MÔ PHỎNG {'log mẫu' if source=='fixture' else 'tuyến hiện tại'}: {state['status']} · {state['index']}/{len(plan['sequence'])} bước.** Không gửi lệnh. {len(state['audit']['blockers'])} điều kiện chưa được xác minh; xem log."
            return state,msg,rows,state
        except Exception as e:return {},'**Không tiếp tục mô phỏng:** '+str(e),[],{'error':str(e),'motion_authorized':False}


def run_hardware_cycle(src,dst,confirmed,publishing):
    """Server-side entry; HardwareCycle retains its existing guards."""
    with work_lock:
        if hardware_cycle.authority is None or not confirmed or publishing or game_bridge.reserved():
            reason = 'Chưa có tuyến gắp đặt đã kiểm chứng.' if hardware_cycle.authority is None else 'Cần DISARM game, xác nhận vận hành có giám sát và tắt gửi game.'
            return ('**Chưa chạy:** '+reason, {'stage':'preflight','status':'blocked','motion_command_attempted':False,'gripper_command_attempted':False,'completed':False},False)
        board_test.clear();corner_test.clear();hover.last_reached=None
        try:
            report=hardware_cycle.run(src,dst,confirmed=confirmed,publishing=publishing)
            msg='**Hoàn tất gắp đặt và về Home.**' if report.get('completed') and report.get('home_reached') else '**Chu trình '+str(report.get('status','unknown'))+'** · '+str(report.get('stage',''))+' · '+str(report.get('error',''))
            return msg,report,False
        except Exception as exc:
            return ('**Lỗi thực thi:** '+str(exc)+' · Kiểm tra thiết bị, không tự thử lại.',{'status':'unknown','error':str(exc),'completed':False},False)


def clear_grasp_preview():
    return 'Chưa lập tuyến.',{},'<p>Chưa có tuyến.</p>',[],{},0


def preview_grasp(src,dst,ok,publishing,use_snapshot=False,diameter=PIECE_DIAMETER_MM,correct_xy=False):
    with work_lock:
        board_test.clear();corner_test.clear()
        try:
            if publishing:raise ValueError('Tắt gửi game trước khi lập tuyến.')
            snapshot=inspect_yolo(src,dst)[1] if use_snapshot else None
            data=pick_place.preview(src,dst,ok,snapshot,diameter,correct_xy)
            review=review_cycle(pick_place,data) if data.get('stage')=='preview_ready' else None
            a=review['audit'] if review else None
        except Exception as e:data={'error':str(e),'motion_authorized':False}
        if data.get('error'):return '**Chưa có tuyến:** '+str(data['error']),{},'<p>Chưa có tuyến.</p>',[],data,0
        labels={'gripper_open':'Mở tay gắp','gripper_close':'Đóng tay gắp','operator_verify_grasp':'Kiểm chứng giữ quân','operator_verify_release':'Kiểm chứng thả quân','arm_preview':'Chuyển động mô phỏng','camera_verify':'Camera kiểm chứng (dự kiến)'}
        leg_labels={'approach_source':'Tiếp cận nguồn','lower_pick':'Hạ tới Z gắp','lift_with_piece':'Nâng quân','transfer_with_piece':'Chuyển ngang','lower_place':'Hạ tới Z đặt','lift_empty':'Nâng tay gắp rỗng','home_J':'Về Home'}
        rows=[[i+1,labels[x['action']],leg_labels.get(x.get('leg'),str(x['mm'])+' mm' if 'mm' in x else '')] for i,x in enumerate(data['sequence'])]
        msg=f"**{src} → {dst} → Home | xem trước.** Z trung chuyển +{data['transit_z_add_mm']:g} mm; Z gắp {data['pick_pose_m_rad'][2]*1000:.3f} mm; Z đặt {data['place_pose_m_rad'][2]*1000:.3f} mm. Chưa xác nhận va chạm khi mang quân. Không gửi lệnh."
        if data.get("alternate_transfer_preview"):msg+="\n\nChặng trung chuyển dùng đường khớp thay thế (chỉ mô phỏng), không phải MoveL thẳng."
        warnings=[x for x in data["planned_route"] if x.get("precision_geometry",{}).get("possible_overlap")]
        msg+=f"\n\nMô hình nhiều khối: {len(warnings)}/{len(data['planned_route'])} chặng có vùng chồng lấn ước lượng. Xem log từng chặng; không phải xác nhận an toàn."
        msg+=f"\n\n**Chưa đủ điều kiện chạy thật ({len(a['blockers'])} mục).**"
        msg+="\n"+"\n".join("- "+x for x in a['blockers'])
        c=review['contact_candidate']
        if c['measured_min_z_mm'] is not None:
            msg+=f"\n\nZ thấp nhất đo được: {c['measured_min_z_mm']:.3f} mm; Mốc dự án {c['candidate_z_mm']:.2f} mm thấp hơn {c['below_measured_min_mm']:.3f} mm (mốc khai báo, không phải đích chạy)."
        return msg,data,grid_route_frame(data,0),rows,data,0


def preview_precision(cell,z,opening,diameter,use_snapshot,publishing):
    with work_lock:
        board_test.clear();corner_test.clear()
        if publishing:return "Tắt gửi game trước khi xem trước.",{}
        if gripper.blocks_arm():return "Ngắt phiên tay gắp độc lập sau khi xác nhận rỗng.",{}
        other='E5' if cell!='E5' else 'E4'
        snapshot=inspect_yolo(cell,other)[1] if use_snapshot else None
        data=precision_preview.plan(cell,z,opening,diameter,snapshot)
        if data.get('error'):return '**Không lập được:** '+str(data['error']),data
        g=data['geometry']
        return (f"**IK đạt, Z đích Base {data['target_m_rad'][2]*1000:.3f} mm.** "
                f"Khoảng hở ước lượng {g['estimated_gap_mm']:.2f} mm ({g['closest_pair']}). "
                "Chỉ xem trước; không có lệnh chuyển động hoặc xác nhận va chạm."),data


DASHBOARD_CSS = (ROOT / "ui" / "dashboard.css").read_text(encoding="utf-8")
# UI presets only: do not write to the hardware on startup or on connect.
GRASP_DEFAULTS = json.loads((ROOT / "config" / "grasp_profile_defaults.json").read_text(encoding="utf-8"))
GRIPPER_PRESETS = json.loads((ROOT / "config" / "gripper_ui_presets.json").read_text(encoding="utf-8"))
IMAGE_VIEWER_JS = (ROOT / "ui" / "image_viewer.js").read_text(encoding="utf-8")

# Disable the in-component fullscreen layer, which can escape the image column.
# Gradio 4/5 and 6 expose different constructor options.
def dashboard_image(**kwargs):
    params = inspect.signature(gr.Image).parameters
    if "buttons" in params:
        kwargs["buttons"] = []
    elif "show_fullscreen_button" in params:
        kwargs["show_fullscreen_button"] = False
    return gr.Image(**kwargs)


def image_zoom(image_id):
    button = gr.Button("Phóng to ảnh", size="sm", variant="secondary", elem_classes=["image-zoom-button"])
    button.click(fn=None, inputs=None, outputs=None, js=IMAGE_VIEWER_JS.replace("__IMAGE_ID__", json.dumps(image_id)), queue=False)
    return button


def nav_handler(page_id):
    def select(evt: gr.SelectData):
        return dashboard_tab(page_id) if evt.selected else gr.skip()
    return select

# Gradio 4/5 accept CSS on Blocks; Gradio 6 moved it to launch().
CSS_AT_LAUNCH = "css" in inspect.signature(gr.Blocks.launch).parameters
BLOCK_STYLE = {} if CSS_AT_LAUNCH else {"css": DASHBOARD_CSS}
NAV_ITEMS = [("01 Camera", "camera"), ("02 Hiệu chuẩn", "calibration"),
             ("03 Robot / Home", "robot"), ("04 Tay gắp", "gripper"),
             ("05 Gắp đặt", "pick"), ("06 Khảo sát", "survey")]

with gr.Blocks(title="Xiangqi UR3e | Dashboard V7.27", fill_width=True, **BLOCK_STYLE) as demo:
    with gr.Column(elem_id="dashboard-header"):
        gr.Markdown("# XIANGQI · UR3e  /  V7.27\nĐiều khiển cục bộ · Một camera · Game có giám sát", elem_id="dashboard-brand")
        telemetry_summary=gr.Markdown("**RTDE:** Tắt theo dõi Z",elem_id="telemetry-summary")
        # Real native tab bar in its own header, independent from the camera and controls.
        nav_tabs = []
        with gr.Tabs(selected="camera", elem_id="dashboard-nav"):
            for label, page_id in NAV_ITEMS:
                with gr.Tab(label, id=page_id) as nav_tab:
                    gr.Markdown("", visible=False)
                nav_tabs.append((nav_tab, page_id))
    with gr.Row(elem_id="dashboard-workspace", equal_height=False):
        with gr.Column(scale=5,min_width=320,elem_id="dashboard-camera"):
            gr.Markdown("### Quan sát & trạng thái", elem_classes=["section-title"])
            camera_health_status=gr.Markdown("Chưa nhận ảnh camera.",elem_id="camera-health")
            publish_game=gr.Checkbox(label="Gửi trạng thái vào game (tắt khi thử robot)",value=False)
            with gr.Accordion("Game thật · xác nhận từng task (không tự chạy)", open=True):
                game_note=gr.Markdown("Đợi Game Server gửi task. Cần route đã nghiệm thu.")
                game_info=gr.JSON(label="Task hiện tại")
                gr.Button("Đọc task đang chờ").click(game_bridge.describe,None,[game_note,game_info],api_name=False)
                game_id=gr.Textbox(label="Nhập đúng taskId đang hiển thị")
                game_ok=gr.Checkbox(label="Đã xác nhận bàn, Home, tay gắp, vùng làm việc an toàn; giám sát trực tiếp",value=False)
                game_result=gr.JSON(label="Nhật ký chu trình thật")
                gr.Button("Xác nhận thực hiện task",variant="primary",interactive=hardware_cycle.authority is not None).click(game_bridge.execute,[game_id,game_ok,publish_game],[game_note,game_result,game_ok,game_id],api_name=False)
            arm_access=gr.Markdown(arm_access_status(),elem_id="arm-access-status")
            demo.load(arm_access_status,None,arm_access)
            with gr.Accordion("Robot · RTDE (Z, tốc độ · chỉ đọc)",open=False,elem_id="robot-telemetry"):
                live_enabled=gr.Checkbox(value=False,label="Theo dõi Z và tốc độ thực qua RTDE (chỉ đọc)")
                with gr.Row():
                    live_z=gr.Number(label="Z Base (mm)",interactive=False)
                    live_above=gr.Number(label="Z so với mốc dự án (mm)",interactive=False)
                with gr.Row():
                    live_speed=gr.Number(label="TCP (m/s)",interactive=False)
                    live_scale=gr.Number(label="Speed scaling (%)",interactive=False)
                live_status=gr.Textbox(label="Trạng thái RTDE",interactive=False)
                live_outputs=[live_z,live_above,live_speed,live_scale,live_status,telemetry_summary]
            with gr.Accordion("Camera nguồn · iVCam",open=True,elem_id="raw-camera-panel"):
                webcam=dashboard_image(label="Camera duy nhất (bật tại đây)",sources=["webcam"],type="numpy",streaming=True,height=180,elem_id="camera-input")
                image_zoom("camera-input")
            keypoints_output=dashboard_image(label="Ảnh camera + ONNX / lưới 90 điểm / A0",height=280,interactive=False,elem_id="camera-overlay")
            image_zoom("camera-overlay")
            gr.Markdown("A0 đỏ · Các góc khác xanh dương · Lưới xanh khi kiểm tra khóa đạt. Ảnh có thể bị che khi robot thao tác.",elem_classes=["small-note"])
            live_timer=gr.Timer(0.5,active=True)
            live_timer.tick(dashboard_telemetry,live_enabled,live_outputs,queue=False,show_progress="hidden")
            live_enabled.change(dashboard_telemetry,live_enabled,live_outputs,queue=False,show_progress="hidden")
            camera_timer=gr.Timer(1.0,active=True)
            camera_timer.tick(dashboard_camera_status,None,camera_health_status,queue=False,show_progress="hidden")
        with gr.Column(scale=7,min_width=320,elem_id="dashboard-controls"):
            with gr.Tabs(selected="camera",elem_id="dashboard-pages") as pages:
                with gr.Tab('01 · Camera / YOLO',id="camera"):
                    gr.Markdown("## 01 · Camera & nhận diện\nNguồn camera và lớp phủ ONNX luôn ở cột quan sát. Dùng cùng một camera cho mọi mục.")
                    with gr.Accordion("Nhận diện bàn cờ / game",open=True):
                        rectified_output=dashboard_image(label="Ảnh chỉnh phối cảnh",height=280,interactive=False,elem_id="camera-rectified")
                        image_zoom("camera-rectified")
                        board_output=gr.HTML(elem_id="recognized-board")
                        with gr.Accordion("Dữ liệu nhận diện / WebSocket",open=False):
                            labels_output=gr.Dataframe(headers=[f"Cột {i + 1}" for i in range(9)],interactive=False,wrap=True)
                            timing_output=gr.Textbox(label="Chẩn đoán",interactive=False)
                            socket_output=gr.Textbox(label="WebSocket",interactive=False)
                    with gr.Accordion("YOLO snapshot / tâm quân",open=True):
                        gr.Markdown("Quân cao 10 mm. Khi chưa có nội tham số camera hoặc dữ liệu mặt trên cũ, tọa độ XY chỉ là chiếu mặt bàn. Để dùng game thật, phải đo mặt trên và kiểm chứng độc lập. Kết quả chưa phải pose gắp.")
                        with gr.Row():
                            source=gr.Dropdown(choices=list(CELLS),value="E4",label="Ô nguồn")
                            destination=gr.Dropdown(choices=list(CELLS),value="E5",label="Ô đích")
                        yolo_btn=gr.Button("YOLO snapshot",variant="primary")
                        yolo_img=dashboard_image(label="YOLO / tâm và độ lệch",height=280,interactive=False,elem_id="camera-yolo")
                        image_zoom("camera-yolo")
                        yolo_json=gr.JSON(label="Tọa độ Base / sai lệch")
                        yolo_btn.click(inspect_yolo,[source,destination],[yolo_img,yolo_json])
                    with gr.Accordion("Hiệu chuẩn mặt trên YOLO cho game thật",open=False):
                        gr.Markdown("Dùng dấu chuẩn đúng tâm giao điểm ở độ cao mặt quân đã đo, cùng camera/độ phân giải. Ghi A0/A8/J0/J8 trước, rồi E4/B7/I1 độc lập. Không lấy điểm dự đoán làm mốc.")
                        top_img=dashboard_image(label="Ảnh nguồn không vẽ lưới",height=280,interactive=False)
                        gr.Button("Chụp ảnh nguồn").click(raw_snapshot,None,top_img)
                        top_cell=gr.Dropdown(choices=['A0','A8','J0','J8','E4','B7','I1'],value='A0',label="Giao điểm")
                        with gr.Row():
                            top_u=gr.Number(label="Pixel u"); top_v=gr.Number(label="Pixel v")
                        top_img.select(select_pixel,None,[top_u,top_v])
                        top_ok=gr.Checkbox(label="Dấu chuẩn ở đúng tâm giao điểm, đúng độ cao mặt quân")
                        top_status=gr.Textbox(label="Kết quả ghi",interactive=False)
                        top_json=gr.JSON(label="Sai số kiểm chứng mặt trên")
                        gr.Button("Ghi điểm mặt trên").click(record_top,[top_cell,top_u,top_v,top_ok],[top_status,top_json])
                with gr.Tab('02 · Hiệu chuẩn',id="calibration"):
                    gr.Markdown("## 02 · Hiệu chuẩn\nĐối chiếu ảnh camera thực bên cạnh trước khi khóa ONNX và xác nhận A0.")
                    pstatus=gr.Textbox(label="Trạng thái ánh xạ đã lưu",interactive=False)
                    with gr.Accordion("1. Khóa ONNX / xác nhận A0 (chỉ khi thiết lập hoặc thay đổi bàn)",open=True):
                        gr.Markdown("Pose P mới ngày 04/12/2026. Khóa lại ONNX nếu bàn hoặc camera đã dịch chuyển, xác nhận lại A0 rồi khảo sát tự động 540 pose. Dữ liệu khảo sát cũ không dùng cho tọa độ mới.")
                        lock_btn=gr.Button("Khóa / khóa lại 4 góc ONNX",variant="primary")
                        status=gr.Textbox(label="Trạng thái khóa",interactive=False)
                        with gr.Accordion("Thông tin khóa / JSON",open=False):
                            report=gr.JSON(label="Thông tin khóa")
                        lock_event=lock_btn.click(lock_board,None,[status,report])
                        with gr.Accordion("Ảnh đối chiếu góc A0 đã khóa",open=True):
                            a0_focus=dashboard_image(label="Ảnh A0 từ camera hoặc sơ đồ khi thiếu ảnh mới",height=230,interactive=False,elem_id="camera-a0")
                            image_zoom("camera-a0")
                            a0_focus_status=gr.Textbox(label="Nguồn ảnh / trạng thái A0",interactive=False)
                            a0_refresh=gr.Button("Cập nhật ảnh đối chiếu",size="sm")
                        a0_refresh.click(show_locked_a0,None,[a0_focus,a0_focus_status])
                        demo.load(show_locked_a0,None,[a0_focus,a0_focus_status])
                        lock_event.then(show_locked_a0,None,[a0_focus,a0_focus_status])
                        with gr.Row():
                            pa0=gr.Dropdown(choices=list(MAPPINGS),value=None,label="P tương ứng A0")
                            hz=gr.Number(value=50,label="Cộng Z mong muốn từ P đo (mm)")
                            hspeed=gr.Dropdown(choices=LINEAR_CHOICES,value=.1,label="MoveL (m/s)")
                            hjs=gr.Dropdown(choices=JOINT_CHOICES,value=.15,label="MoveJ (rad/s)")
                        hdirect=gr.Button("Lập tuyến đến P (tự chọn Z)",variant="primary")
                        hsummary=gr.Markdown("Chọn P và lập tuyến.")
                        hroute=gr.State({});htoken=gr.State(None)
                        hview=gr.HTML();hpercent=gr.Slider(0,100,value=0,step=1,label="Xem tuyến P danh định")
                        hpercent.change(corner_frame,[hroute,hpercent],hview)
                        hdirect_ok=gr.Checkbox(label="Đã kiểm tra tuyến, khoảng hở thực tế; tay gắp rỗng, có giám sát",value=False)
                        hexecute=gr.Button("Chạy tuyến P (robot thật)",variant="stop",interactive=False)
                        pbtn=gr.Button("Xác nhận đúng A0 / lưu 90 điểm",variant="primary",visible=False)
                        with gr.Accordion("Chi tiết kỹ thuật P / JSON",open=False):
                            hresult=gr.JSON(label="Kết quả thử P")
                        with gr.Accordion("Thông tin ánh xạ / tệp xuất",open=False):
                            pjson=gr.JSON(label="Thông tin ánh xạ")
                            pfiles=gr.File(label="CSV + JSON",file_count="multiple")
                        houtputs=[hsummary,hresult,hroute,hview,hpercent,hdirect_ok,htoken,hexecute,pbtn]
                        p_plan_event=hdirect.click(corner_plan,[pa0,hz,hspeed,hjs,publish_game],houtputs)
                        p_move_event=hexecute.click(corner_execute,[htoken,hdirect_ok,publish_game],[hsummary,hresult,hdirect_ok,htoken,hexecute,pbtn])
                        for component in (pa0,hz,hspeed,hjs,publish_game):component.input(reset_corner,None,houtputs)
                        lock_event.then(reset_corner,None,houtputs)
                        bind_event=pbtn.click(confirm_hover,[pa0,hz],[pstatus,pjson,pfiles,pbtn])
                        gr.Button("Xuất bảng 90 điểm").click(export_reference,None,[pstatus,pjson,pfiles])
                        demo.load(registration_status,None,[pa0,pstatus,pjson])
                        lock_event.then(registration_status,None,[pa0,pstatus,pjson])
                with gr.Tab('03 · Robot / Home',id="robot"):
                    gr.Markdown("## 03 · Robot / Home")
                    with gr.Accordion("Điều khiển chuyển động",open=True):
                        gr.Markdown("**1. Chọn điểm → 2. Lập tuyến → 3. Xem và xác nhận → 4. Chạy.** Chỉ thử tay gắp rỗng, giám sát tại chỗ. Mô hình gần đúng không bảo đảm tránh va chạm.")
                        with gr.Row():
                            gcell=gr.Dropdown(choices=list(CELLS),value="E4",label="Giao điểm / nguồn")
                            gz=gr.Number(value=50,label="Cộng Z mong muốn (mm)")
                            gs=gr.Dropdown(choices=LINEAR_CHOICES,value=0.1,label="MoveL (m/s)")
                            gjs=gr.Dropdown(choices=JOINT_CHOICES,value=0.15,label="MoveJ (rad/s)")
                        with gr.Row():
                            go=gr.Button("Lập tuyến đến điểm (tự chọn Z)",variant="primary")
                            gh=gr.Button("Lập tuyến về Home",variant="secondary")
                        with gr.Accordion("Thử cả lượt nguồn → đích → Home (không gắp)",open=False):
                            with gr.Row():
                                gdest=gr.Dropdown(choices=list(CELLS),value="E5",label="Ô đích")
                                gcycle=gr.Button("Lập tuyến cả lượt")
                        gsummary=gr.Markdown("Chọn giao điểm, rồi lập tuyến.")
                        groute=gr.State({})
                        gview=gr.HTML("<p>Chưa có tuyến để xem.</p>")
                        gpercent=gr.Slider(0,100,value=0,step=1,label="Xem từng bước (mô hình danh định, không phải mesh thật)")
                        gpercent.change(grid_route_frame,[groute,gpercent],gview)
                        gtoken=gr.State(None)
                        gok=gr.Checkbox(value=False,label="Đã kiểm tra tuyến, khoảng hở toàn thân/tay gắp rỗng, TCP/payload, vùng bảo vệ; có giám sát tại chỗ")
                        gexecute=gr.Button("Chạy tuyến (robot thật)",variant="primary",interactive=False)
                        gr.Markdown("Nút chạy sáng khi đã có tuyến hợp lệ. Nếu chưa xác nhận, chương trình chỉ báo lý do, không gửi lệnh và không xóa tuyến.")
                        with gr.Accordion("Trả quyền cánh tay sau khi thử tay gắp",open=False):
                            release_empty=gr.Checkbox(value=False,label="Tay gắp thật rỗng, đứng yên, đã kiểm tra trực tiếp")
                            release_arm=gr.Button("Ngắt phiên COM / trả quyền cánh tay")
                            release_note=gr.Markdown("Chỉ cần dùng nếu phiên tay gắp thật đang khóa cánh tay.")
                        gv=gr.Button("Xác nhận TCP đúng trên giao điểm",visible=False)
                        with gr.Accordion("Chi tiết kỹ thuật / JSON / tiến độ 90 điểm",open=False):
                            gr.Markdown("Tốc độ >0,1 m/s hoặc >0,15 rad/s chỉ xem trước. Max tham chiếu 3 m/s và 3,14 rad/s chưa được kiểm chứng. Không tự phục hồi khi lỗi.")
                            gtarget=gr.JSON(label="Pose đích yêu cầu (m, rad)")
                            gresult=gr.JSON(label="Kết quả / trạng thái robot")
                            progress=gr.JSON(label="Tiến độ kiểm chứng 90 điểm")
                        for component in (gcell,gz): component.change(grid_preview,[gcell,gz],gtarget)
                        demo.load(grid_preview,[gcell,gz],gtarget)
                        demo.load(grid_progress,None,progress)
                        plan_outputs=[gsummary,gresult,groute,gview,gpercent,gok,gv,gtoken,gexecute]
                        execute_outputs=[gsummary,gresult,gok,gv,gtoken,gexecute]
                        go.click(grid_run,[gcell,gz,gs,gjs,publish_game],plan_outputs).then(reset_corner,None,houtputs)
                        gh.click(grid_home,[gcell,gz,gs,gjs,publish_game],plan_outputs).then(reset_corner,None,houtputs)
                        gcycle.click(grid_cycle,[gcell,gdest,gz,gs,gjs,publish_game],plan_outputs).then(reset_corner,None,houtputs)
                        gexecute.click(grid_execute,[gtoken,gok,publish_game],execute_outputs)
                        gv.click(grid_verify,gcell,[progress,gv])
                        for component in (gcell,gz,gs,gjs,gdest,publish_game): component.input(reset_grid,None,plan_outputs)
                        lock_event.then(reset_grid,None,plan_outputs).then(grid_progress,None,progress)
                        bind_event.then(reset_grid,None,plan_outputs).then(grid_progress,None,progress).then(grid_preview,[gcell,gz],gtarget)
                        p_plan_event.then(reset_grid,None,plan_outputs)
                        p_move_event.then(reset_grid,None,plan_outputs)

                with gr.Tab('04 · Tay gắp',id="gripper"):
                    gr.Markdown("## 04 · Tay gắp SUSGRIP-2F")
                    with gr.Accordion("Điều khiển SUSGRIP-2F",open=True):
                        gr.Markdown("Thử độc lập khi cánh tay đứng yên. Kết nối chỉ đọc, không tự đóng/mở. Tắt AUC/GUI driver cũ để giải phóng COM. Trong phiên tay gắp thật, nút chạy cánh tay bị chặn ở backend; ngắt phiên khi tay gắp rỗng, đứng yên. Dừng vật lý phải sẵn sàng; ngắt COM không phải lệnh dừng.")
                        with gr.Row():
                            grip_mode=gr.Dropdown(choices=[('Robot thật','hardware'),('Mô phỏng','simulation')],value='hardware',label='Chế độ')
                            grip_port=gr.Textbox(value='COM3',label='Cổng COM')
                            grip_id=gr.Number(value=2,precision=0,label='ID Modbus')
                            grip_baud=gr.Number(value=115200,precision=0,label='Baud')
                        with gr.Row():
                            grip_connect=gr.Button('Kết nối',variant='primary')
                            grip_read=gr.Button('Đọc trạng thái')
                            grip_disconnect=gr.Button('Ngắt phiên')
                        grip_note=gr.Textbox(value='Chưa kết nối',label='Trạng thái',interactive=False)
                        with gr.Row():
                            grip_position=gr.Number(label='Độ mở đọc từ driver (mm)',interactive=False)
                            grip_obj=gr.Textbox(label='Mã trạng thái vật',interactive=False)
                        with gr.Row():
                            grip_open=gr.Number(value=GRIPPER_PRESETS['open_mm'],precision=0,label='Vị trí mở (mm)')
                            grip_close=gr.Number(value=GRIPPER_PRESETS['close_mm'],precision=0,label='Vị trí đóng (mm)')
                            grip_target=gr.Number(value=GRIPPER_PRESETS['custom_mm'],precision=0,label='Vị trí tùy chọn (mm)')
                        gr.Markdown('Preset mặc định 130 / 1 / 40 mm theo yêu cầu. Không tự gửi lệnh khi mở giao diện hoặc kết nối. Vị trí đóng hết không phải thông số gắp quân đã hiệu chuẩn; chỉ thử khi vùng kẹp thông thoáng.')
                        grip_ok=gr.Checkbox(value=False,label='Đã kiểm tra vùng kẹp, thông số, cánh tay đứng yên và có giám sát')
                        with gr.Row():
                            grip_open_btn=gr.Button('Mở',variant='primary')
                            grip_close_btn=gr.Button('Đóng',variant='primary')
                            grip_go=gr.Button('Đến vị trí')
                        grip_empty=gr.Checkbox(value=False,label='Tay gắp rỗng, không còn chuyển động (để ngắt phiên thật)')
                        with gr.Accordion('Thông số tùy chọn / JSON',open=False):
                            with gr.Row():
                                grip_os=gr.Checkbox(value=False,label='Ghi tốc độ')
                                grip_speed=gr.Number(value=10,precision=0,label='Tốc độ (mm/s)')
                                grip_of=gr.Checkbox(value=False,label='Ghi lực')
                                grip_force=gr.Number(value=10,precision=0,label='Lực (%)')
                            gr.Markdown('Không đánh dấu = giữ nguyên tham số đang có trên thiết bị. Không tự ghi offset, mode hoặc cấu hình bảo vệ.')
                            grip_json=gr.JSON(label='Dữ liệu driver / lỗi')
                        grip_outputs=[grip_note,grip_position,grip_obj,grip_json]
                        for component in (grip_mode,grip_port,grip_id,grip_baud):
                            component.change(lambda: (False,False),None,[grip_ok,grip_empty])
                        grip_connect.click(lambda *a:grip_action('connect',*a),[grip_mode,grip_port,grip_id,grip_baud],grip_outputs).then(arm_access_status,None,arm_access)
                        grip_read.click(lambda:grip_action('read'),None,grip_outputs).then(arm_access_status,None,arm_access)
                        grip_disconnect.click(lambda x:grip_action('disconnect',x),grip_empty,grip_outputs).then(arm_access_status,None,arm_access).then(lambda:False,None,grip_empty)
                        release_arm.click(release_arm_access,release_empty,[release_note,*grip_outputs,release_empty,grip_empty,grip_ok,arm_access])
                        for btn,target in [(grip_open_btn,grip_open),(grip_close_btn,grip_close),(grip_go,grip_target)]:
                            btn.click(lambda *a:grip_action('move',*a),[target,grip_ok,grip_os,grip_speed,grip_of,grip_force,publish_game,grip_mode,grip_port,grip_id,grip_baud],grip_outputs).then(arm_access_status,None,arm_access).then(reset_grid,None,plan_outputs).then(reset_corner,None,houtputs)
                with gr.Tab("05 · Gắp đặt",id="pick"):
                    gr.Markdown("## 05 · Gắp đặt")
                    with gr.Accordion("0. Chẩn đoán Z thấp (không di chuyển)",open=False):
                        gr.Markdown("Đưa robot tới phía trên đúng ô bằng chế độ Robot / Home hoặc Pendant. Chỉ truy vấn đoạn Z tại XY hiện tại, giữ nguyên hướng. Mô hình nhiều khối là tham chiếu, không cấp quyền chạy.")
                        with gr.Row():
                            precision_cell=gr.Dropdown(choices=list(CELLS),value="D4",label="Ô hiện tại")
                            precision_z=gr.Number(value=0,label="Cộng Z từ mốc dự án (mm; 0 = 5,75 Base)")
                            precision_opening=gr.Number(value=40,label="Độ mở giả lập (mm)")
                        with gr.Row():
                            precision_diameter=gr.Number(value=PIECE_DIAMETER_MM,label="Đường kính quân đã đo (mm)")
                            precision_camera=gr.Checkbox(value=False,label="Lấy snapshot YOLO mới (chỉ khi camera thấy rõ bàn)")
                        precision_btn=gr.Button("Kiểm tra nâng/hạ Z (chỉ xem trước)",variant="primary")
                        precision_status=gr.Markdown("Chưa kiểm tra.")
                        with gr.Accordion("Chi tiết mô hình / IK",open=False):
                            precision_json=gr.JSON()
                        precision_btn.click(preview_precision,[precision_cell,precision_z,precision_opening,precision_diameter,precision_camera,publish_game],[precision_status,precision_json])
                        for comp in (precision_cell,precision_z,precision_opening,precision_diameter,precision_camera,publish_game):
                            comp.change(lambda: ("Thông số thay đổi; kiểm tra lại.",{}),None,[precision_status,precision_json])
                    with gr.Accordion("1. Dạy pose gắp và đặt",open=False):
                        gr.Markdown("### 1. Dạy pose gắp và đặt\nDùng Pendant ở tốc độ thấp, kiểm tra vùng thao tác. Thử một quân đứng riêng; ghi TCP ở đúng vị trí kẹp giữ và đúng vị trí đã thả. Không tự hạ robot. Dùng mục Tay gắp để mở/đóng khi robot đứng yên. Có thể dạy cả hai mẫu ngay cùng một ô; không cần mang quân sang ô khác để lấy mẫu.")
                        with gr.Row():
                            teach_role=gr.Radio(choices=[("Gắp đã giữ quân","pick"),("Đặt đã thả quân","place")],value="pick",label="Mẫu cần lưu")
                            teach_cell=gr.Dropdown(choices=list(CELLS),value="E4",label="Ô thực tế")
                        gr.Markdown("Cấu hình dùng chung cho cả hai mẫu. Đổi thông số sẽ bắt đầu bộ mẫu mới; bộ cũ được lưu trong history. Mặc định thử nghiệm 40/33, không gửi lệnh.")
                        with gr.Row():
                            teach_open=gr.Number(value=GRASP_DEFAULTS["open_mm"],precision=0,label="Vị trí mở đã thử (mm)")
                            teach_close=gr.Number(value=GRASP_DEFAULTS["close_mm"],precision=0,label="Lệnh đóng đã thử (mm)")
                        teach_ok=gr.Checkbox(label="Đã kiểm tra đúng ô, Active TCP175, vị trí ngón gắp và giữ/thả quân thực tế",value=False)
                        with gr.Row():
                            teach_save=gr.Button("Ghi TCP thực (chỉ đọc)",variant="primary")
                            teach_read=gr.Button("Xem mẫu đã lưu")
                        teach_summary=gr.Markdown("Chưa đọc mẫu.")
                        with gr.Accordion("Chi tiết mẫu hiệu chuẩn",open=False):
                            teach_json=gr.JSON()
                        teach_event=teach_save.click(teach_grasp,[teach_role,teach_cell,teach_open,teach_close,teach_ok,publish_game],[teach_summary,teach_json,teach_ok])
                        teach_read.click(read_grasp,None,[teach_summary,teach_json]).then(read_teach_defaults,None,[teach_open,teach_close])
                        demo.load(read_grasp,None,[teach_summary,teach_json]).then(read_teach_defaults,None,[teach_open,teach_close])
                    with gr.Accordion("2. Kiểm tra chu trình hai ô",open=True):
                        gr.Markdown("### 2. Gắp đặt giữa hai ô\nChạy thật cần bộ cấp tuyến đã kiểm chứng và phiên SUSGRIP thật đang kết nối. Bản hiện tại chưa có bộ cấp tuyến này. Riêng chức năng xem trước vẫn yêu cầu ngắt phiên COM đúng quy trình khi tay gắp rỗng và robot về Home; chỉ truy vấn IK, không gửi lệnh chuyển động.")
                        with gr.Row():
                            pp_src=gr.Dropdown(choices=list(CELLS),value="E4",label="Nguồn")
                            pp_dst=gr.Dropdown(choices=list(CELLS),value="E5",label="Đích")
                        with gr.Row():
                            pp_camera=gr.Checkbox(value=False,label="YOLO snapshot mới (robot Home, bàn nhìn rõ)")
                            pp_correct=gr.Checkbox(value=False,label="Dùng XY tâm YOLO (chỉ xem trước)")
                            pp_diameter=gr.Number(value=PIECE_DIAMETER_MM,label="Đường kính quân đã đo (mm)")
                        pp_ok=gr.Checkbox(label="Nguồn có quân, đích trống, robot đứng yên ở Home, khu vực thông thoáng, vận hành có giám sát",value=False)
                        hardware_btn=gr.Button("Thực hiện gắp → đặt → Home",variant="primary",interactive=hardware_cycle.authority is not None)
                        hardware_status=gr.Markdown("Chưa có bộ cấp tuyến đã kiểm chứng; nút chạy thật chưa khả dụng." if hardware_cycle.authority is None else "Chưa chạy chu trình.")
                        with gr.Accordion("Nhật ký thực thi phần cứng",open=False):
                            hardware_log=gr.JSON()
                        hardware_btn.click(run_hardware_cycle,[pp_src,pp_dst,pp_ok,publish_game],[hardware_status,hardware_log,pp_ok],api_name=False)
                        pp_btn=gr.Button("Kiểm tra tuyến (chỉ xem trước)")
                        pp_status=gr.Markdown("Chưa lập tuyến.")
                        pp_state=gr.State({})
                        pp_view=gr.HTML()
                        pp_slider=gr.Slider(0,100,value=0,step=1,label="Xem quỹ đạo danh định (%)")
                        pp_steps=gr.Dataframe(headers=["Bước","Thao tác","Chi tiết"],interactive=False)
                        with gr.Accordion("Log kiểm tra IK / tuyến",open=False):
                            pp_json=gr.JSON()
                        pp_event=pp_btn.click(preview_grasp,[pp_src,pp_dst,pp_ok,publish_game,pp_camera,pp_diameter,pp_correct],[pp_status,pp_state,pp_view,pp_steps,pp_json,pp_slider])
                        pp_slider.change(grid_route_frame,[pp_state,pp_slider],pp_view)
                        for comp in (pp_src,pp_dst,pp_ok,publish_game,pp_camera,pp_diameter,pp_correct):
                            comp.change(clear_grasp_preview,None,[pp_status,pp_state,pp_view,pp_steps,pp_json,pp_slider])
                        pp_outputs=[pp_status,pp_state,pp_view,pp_steps,pp_json,pp_slider]
                    with gr.Accordion("3. Chẩn đoán nâng cao / mô phỏng từng bước",open=False):
                        gr.Markdown("Mô phỏng từ log thực nghiệm E4 → E5 đi kèm hoặc tuyến vừa lập ở mục 2. Dữ liệu phản hồi ở đây là giả lập; các cảnh báo hình học vẫn giữ nguyên. Không gửi lệnh UR3e/SUSGRIP.")
                        cy_source=gr.Radio(choices=[('Log E4 → E5 đã thu (offline, không cần robot)','fixture'),('Tuyến vừa lập ở mục 2','current')],value='fixture',label='Nguồn mô phỏng')
                        cy_scenario=gr.Dropdown(choices=[('Theo mẫu đã dạy','normal'),('Gắp hụt','miss'),('Phản hồi không rõ','ambiguous'),('Lỗi thiết bị','fault'),('Thả không thành công','release_failed'),('Camera không khớp','camera_failed')],value='normal',label='Kịch bản giả lập')
                        with gr.Row():
                            cy_start=gr.Button('Bắt đầu mô phỏng',variant='primary')
                            cy_next=gr.Button('Bước tiếp theo')
                            cy_clear=gr.Button('Đặt lại mô phỏng')
                        cy_state=gr.State({})
                        cy_status=gr.Markdown('Chưa bắt đầu mô phỏng.')
                        cy_steps=gr.Dataframe(headers=['Bước','Thao tác','Chặng / mm','Kết quả giả lập'],interactive=False)
                        with gr.Accordion('Chẩn đoán từng chặng / nhật ký mô phỏng',open=False):
                            cy_json=gr.JSON()
                        cy_out=[cy_state,cy_status,cy_steps,cy_json]
                        cy_start.click(lambda p,s,c,r:cycle_ui('start',p,s,c,r),[pp_state,cy_state,cy_scenario,cy_source],cy_out)
                        cy_next.click(lambda p,s,c,r:cycle_ui('next',p,s,c,r),[pp_state,cy_state,cy_scenario,cy_source],cy_out)
                        cy_clear.click(cycle_reset,None,cy_out)
                        cy_scenario.change(cycle_reset,None,cy_out)
                        cy_source.change(cycle_reset,None,cy_out)
                        pp_state.change(cycle_reset,None,cy_out)
                        gr.Markdown('**Chạy thật: chưa triển khai.** Kết quả mô phỏng không mở khóa cánh tay.')
                    with gr.Accordion("4. Đọc phản hồi giữ/thả (không điều khiển)",open=False):
                        gr.Markdown('Dùng khi tay gắp thật đã dừng và đang kết nối độc lập. Đọc liên tiếp trạng thái tay gắp và TCP/góc khớp UR3e khi đứng yên, lưu log live_evidence. Không gửi lệnh; kết quả chỉ là dấu hiệu, không xác nhận quân đang được giữ.')
                        evidence_phase=gr.Radio(choices=[('Gắp','pick'),('Thả','place')],value='pick',label='Pha kiểm tra')
                        evidence_read=gr.Button('Đọc và phân loại phản hồi')
                        evidence_status=gr.Markdown()
                        evidence_json=gr.JSON()
                        evidence_read.click(read_grasp_evidence,evidence_phase,[evidence_status,evidence_json])
                    teach_event.then(clear_grasp_preview,None,pp_outputs).then(reset_grid,None,plan_outputs).then(reset_corner,None,houtputs)
                    pp_event.then(reset_grid,None,plan_outputs).then(reset_corner,None,houtputs)
                    lock_event.then(clear_grasp_preview,None,pp_outputs).then(read_grasp,None,[teach_summary,teach_json])
                    bind_event.then(clear_grasp_preview,None,pp_outputs).then(read_grasp,None,[teach_summary,teach_json])
                with gr.Tab("06 · Khảo sát / Mô phỏng",id="survey"):
                    gr.Markdown("## 06 · Khảo sát & mô phỏng")
                    with gr.Accordion("3. Bản đồ khả năng tiếp cận (không chuyển động)",open=False):
                        gr.Markdown("Khảo sát 90 × 6 độ cao bằng IK và giới hạn gốc trên UR3e. Robot đứng yên; yêu cầu Remote và không có chương trình điều khiển khác. Màu xanh chỉ là pose ứng viên, không kiểm tra tự va chạm hay vật cản. Bản V7.23 sử dụng dữ liệu này làm ứng viên, kiểm tra lại trên robot trước khi lập tuyến.")
                        with gr.Row():
                            rheight=gr.Dropdown(choices=list(HEIGHTS),value=100,label="Cộng Z (mm)")
                            rcell=gr.Dropdown(choices=list(CELLS),value="E8",label="Xem chi tiết điểm")
                            rscan=gr.Button("Khảo sát 540 pose (không di chuyển)",variant="primary")
                        rmap=gr.HTML()
                        rsummary=gr.JSON(label="Tổng hợp / lỗi truy vấn")
                        rdetail=gr.JSON(label="Chi tiết 6 độ cao của điểm đã chọn")
                        rfiles=gr.File(label="Kết quả khảo sát CSV + JSON",file_count="multiple")
                        with gr.Row():
                            rnote=gr.Textbox(label="Ghi chú vật cản / tự va chạm đã quan sát (tùy chọn)",placeholder="Ví dụ: thân robot chạm tay gắp khi tiếp cận E8 từ ...")
                            rmark=gr.Button("Lưu cảnh báo tại điểm đang chọn")
                        rout=[rmap,rdetail,rsummary,rfiles]
                        rscan.click(reach_scan,[rheight,rcell,publish_game],rout)
                        rmark.click(reach_mark,[rheight,rcell,rnote],rout)
                        for component in (rheight,rcell): component.change(reach_view,[rheight,rcell],rout)
                        demo.load(reach_view,[rheight,rcell],rout)
                        lock_event.then(reach_view,[rheight,rcell],rout)
                        bind_event.then(reach_view,[rheight,rcell],rout)
                    with gr.Accordion("4. Lập quỹ đạo mở rộng V7.22 (chỉ mô phỏng)",open=False):
                        gr.Markdown("**Không điều khiển robot.** Mô hình DH UR3e danh định, hình học capsule ước lượng, chưa có mesh chính thức hoặc kích thước tay gắp thực. Kết quả không xác nhận tránh va chạm. Không dùng tuyến này để chạy UR3e thật; mục 2 dùng bộ lập tuyến thích ứng riêng, kiểm tra lại trên controller.")
                        with gr.Row():
                            msource=gr.Dropdown(choices=list(CELLS),value="E8",label="Nguồn")
                            mdest=gr.Dropdown(choices=["Chỉ thử một điểm"]+list(CELLS),value="J0",label="Đích")
                            mh=gr.Dropdown(choices=[20,30,50],value=20,label="Cộng Z thao tác (mm, mô phỏng hover)")
                        mextra=gr.Checkbox(value=False,label="Tìm thêm nghiệm IK danh định (chưa xác nhận trên robot)")
                        with gr.Row():
                            mplan=gr.Button("Lập tuyến Home → nguồn → đích → Home",variant="primary")
                            mcover=gr.Button("Mô phỏng Home → từng điểm → Home (90 điểm)")
                        mstate=gr.State({})
                        mview=gr.HTML()
                        mslider=gr.Slider(0,100,value=0,step=1,label="Vị trí xem trước trên tuyến (%)")
                        mreport=gr.JSON(label="Tuyến thử / khoảng hở mô hình (không phải khoảng hở thực)")
                        mtable=gr.Dataframe(headers=["Ô","Kết quả mô phỏng","+Z trung chuyển","Khoảng hở mô hình (mm)","Cặp hình học gần nhất"],interactive=False)
                        msummary=gr.JSON(label="Tổng hợp 90 tuyến mô phỏng")
                        mfile=gr.File(label="Kết quả mô phỏng JSON")
                        mplan.click(preview_plan,[msource,mdest,mh,mextra],[mstate,mview,mreport,mslider])
                        mslider.change(preview_frame,[mstate,mslider],mview)
                        mcover.click(preview_coverage,mh,[mtable,msummary,mfile])
    for nav_tab, page_id in nav_tabs:
        nav_tab.select(nav_handler(page_id),None,pages,queue=False,show_progress="hidden",trigger_mode="always_last")
    webcam.stream(fn=detect_frame,inputs=[webcam,publish_game],outputs=[keypoints_output,rectified_output,labels_output,board_output,timing_output,socket_output],stream_every=0.5,concurrency_limit=1)

if __name__ == "__main__":
    game_bridge.start()
    demo.queue()
    demo.launch(server_name="127.0.0.1",server_port=int(os.getenv("GRADIO_PORT","7860")), **({"css": DASHBOARD_CSS} if CSS_AT_LAUNCH else {}))
