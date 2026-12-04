"""UR3e RTDE adapter – motion-channel commissioning only.

This build intentionally contains NO gripper driver and NO RTDE I/O client.
It can read robot state and, after all motion-safety gates, open an RTDE Control
channel. Physical Xiangqi Pick & Place remains disabled until a separately
commissioned end-effector driver is added back.
"""
from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Sequence

import yaml

from robot_controller.board_geometry import BoardGeometry, validate_pose_in_workspace


class UR3eRTDEAdapter:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Robot config not found: {self.config_path}")
        self.cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.ip = str(self.cfg.get("robot", {}).get("ip", "192.168.1.10"))
        self.rtde_c = None
        self.rtde_r = None
        self.geometry: BoardGeometry | None = None
        self.connected = False
        self.armed = False
        self.task_lock = threading.Lock()
        self._connect_error: str | None = None
        self._calibration_error: str | None = None
        self._last_status: dict = {}
        self._load_geometry()

    def _load_geometry(self) -> None:
        calibration = self.cfg.get("calibration", {}) or {}
        try:
            self.geometry = BoardGeometry.from_calibration(
                calibration, int(calibration.get("normal_sign", 1))
            )
        except Exception as exc:
            self.geometry = None
            self._calibration_error = str(exc)
        else:
            self._calibration_error = None

    def connect(self) -> dict:
        """Open RTDE Receive only. No motion or tool output is sent."""
        try:
            from rtde_receive import RTDEReceiveInterface
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu ur-rtde. Cài bằng: python -m pip install -r requirements-robot.txt"
            ) from exc

        self.close()
        try:
            self.rtde_r = RTDEReceiveInterface(self.ip)
            tcp = [float(v) for v in self.rtde_r.getActualTCPPose()]
            joints = [float(v) for v in self.rtde_r.getActualQ()]
            if len(tcp) != 6 or len(joints) != 6 or not all(math.isfinite(v) for v in tcp + joints):
                raise RuntimeError("UR3e RTDE trả về TCP/joint state không hợp lệ")
            self.connected = True
            self._connect_error = None
            self._last_status = self.read_status()
            return self._last_status
        except Exception as exc:
            self.connected = False
            self._connect_error = str(exc)
            self._close_receive()
            raise RuntimeError(f"Không đọc được RTDE từ {self.ip}: {exc}") from exc

    def _close_receive(self) -> None:
        if self.rtde_r is not None:
            try:
                disconnect = getattr(self.rtde_r, "disconnect", None)
                if callable(disconnect):
                    disconnect()
            except Exception:
                pass
        self.rtde_r = None
        self.connected = False

    def read_status(self) -> dict:
        if not self.connected or self.rtde_r is None:
            return {"connected": False, "robot_ip": self.ip, "error": self._connect_error}
        try:
            status = {
                "connected": True,
                "robot_ip": self.ip,
                "tcp_pose_m_rad": [float(v) for v in self.rtde_r.getActualTCPPose()],
                "actual_q_rad": [float(v) for v in self.rtde_r.getActualQ()],
                "armed": self.armed,
            }
            for name in ("getRobotMode", "getSafetyMode", "getSafetyStatusBits"):
                method = getattr(self.rtde_r, name, None)
                if callable(method):
                    try:
                        status[name] = str(method())
                    except Exception:
                        status[name] = "unavailable"
            self._last_status = status
            return status
        except Exception as exc:
            self.connected = False
            self._connect_error = str(exc)
            return {"connected": False, "robot_ip": self.ip, "armed": self.armed, "error": str(exc)}

    def readiness(self) -> dict:
        """Evaluate motion-channel gates only; Pick & Place is explicitly unavailable."""
        if self.connected and self.rtde_r is not None:
            self.read_status()

        safety = self.cfg.get("safety", {}) or {}
        motion = self.cfg.get("motion", {}) or {}
        control = self.cfg.get("control", {}) or {}
        reasons: list[str] = []

        if not self.connected:
            reasons.append("RTDE Receive chưa kết nối tới UR3e")
        if str(self.cfg.get("robot", {}).get("model", "ur3e")).lower() != "ur3e":
            reasons.append("robot.model phải là ur3e")

        mode = str(control.get("mode", "unverified")).lower()
        if mode == "remote_control":
            if os.getenv("UR3E_REMOTE_CONTROL_CONFIRMED") != "YES":
                reasons.append("Chưa xác nhận Remote Control trên teach pendant: UR3E_REMOTE_CONTROL_CONFIRMED=YES")
        elif mode == "external_control_urcapx":
            if os.getenv("UR3E_EXTERNAL_CONTROL_READY") != "YES":
                reasons.append("Chưa xác nhận External Control URCapX đã sẵn sàng: UR3E_EXTERNAL_CONTROL_READY=YES")
            port = int((control.get("external_control", {}) or {}).get("ur_cap_port", 50002))
            if not (1024 <= port <= 65535):
                reasons.append("control.external_control.ur_cap_port không hợp lệ")
        else:
            reasons.append("control.mode phải là remote_control hoặc external_control_urcapx")

        if not bool(safety.get("enable_motion", False)) or os.getenv("UR3E_ENABLE_MOTION") != "YES":
            reasons.append("Chưa bật hai khóa chuyển động: safety.enable_motion=true và UR3E_ENABLE_MOTION=YES")
        if os.getenv("UR3E_CELL_SAFETY_CHECKED") != "YES":
            reasons.append("Chưa xác nhận cell/E-stop/safety: UR3E_CELL_SAFETY_CHECKED=YES")
        if os.getenv("UR3E_RISK_ASSESSMENT_DONE") != "YES":
            reasons.append("Chưa hoàn tất đánh giá rủi ro và vùng hoạt động: UR3E_RISK_ASSESSMENT_DONE=YES")
        if not bool(safety.get("tcp_payload_verified", False)):
            reasons.append("Chưa xác nhận TCP và payload/CoG của toàn bộ cụm tool trên pendant")
        if not bool(safety.get("collision_review_verified", False)) or os.getenv("UR3E_COLLISION_REVIEW_DONE") != "YES":
            reasons.append("Chưa rà soát va chạm đường đi, camera bracket và toàn bộ cụm tool: UR3E_COLLISION_REVIEW_DONE=YES")

        if bool(safety.get("require_normal_safety_mode", True)):
            safety_mode = self._last_status.get("getSafetyMode")
            safety_mode_text = str(safety_mode).strip().upper() if safety_mode is not None else "UNAVAILABLE"
            if safety_mode_text not in {"1", "NORMAL", "NORMAL_MODE"} and not safety_mode_text.endswith(".NORMAL_MODE"):
                reasons.append(f"UR safety mode chưa NORMAL (đang là {safety_mode_text}); không cho phép ARM/move")
        if os.getenv("UR3E_CONFIRM_IP") != self.ip:
            reasons.append(f"Chưa xác nhận đúng robot IP: đặt UR3E_CONFIRM_IP={self.ip}")

        if self.geometry is None:
            reasons.append(f"Calibration bàn chưa hợp lệ: {self._calibration_error}")

        approach = motion.get("approach_clearance_m")
        lift = motion.get("lift_clearance_m")
        if not isinstance(approach, (int, float)) or not (0.005 <= float(approach) <= 0.150):
            reasons.append("approach_clearance_m phải được đo, trong khoảng 5–150 mm")
        if not isinstance(lift, (int, float)) or not (0.010 <= float(lift) <= 0.200):
            reasons.append("lift_clearance_m phải được đo, trong khoảng 10–200 mm")
        if isinstance(approach, (int, float)) and isinstance(lift, (int, float)) and float(lift) < float(approach):
            reasons.append("lift_clearance_m phải lớn hơn hoặc bằng approach_clearance_m")

        workspace = motion.get("workspace", {}) or {}
        if workspace.get("min_base_m") is None or workspace.get("max_base_m") is None:
            reasons.append("Chưa đo workspace AABB min_base_m/max_base_m trong hệ Base")
        else:
            try:
                lo = [float(v) for v in workspace["min_base_m"]]
                hi = [float(v) for v in workspace["max_base_m"]]
                if len(lo) != 3 or len(hi) != 3 or any(lo[i] >= hi[i] for i in range(3)):
                    raise ValueError("AABB phải có 3 trục và min < max")
            except Exception as exc:
                reasons.append(f"Workspace AABB không hợp lệ: {exc}")

        speed = float(motion.get("speed_m_s", 0.01))
        accel = float(motion.get("acceleration_m_s2", 0.03))
        if not (0.005 <= speed <= 0.05):
            reasons.append("speed_m_s vượt giới hạn commissioning 0.005..0.05 m/s")
        if not (0.01 <= accel <= 0.15):
            reasons.append("acceleration_m_s2 vượt giới hạn commissioning 0.01..0.15 m/s²")

        return {
            "ready": not reasons,
            "connected": self.connected,
            "armed": self.armed,
            "robot_ip": self.ip,
            "backend": "ur_rtde",
            "model": "ur3e",
            "reasons": reasons,
            "calibration_loaded": self.geometry is not None,
            "motion_enabled": bool(safety.get("enable_motion", False)) and os.getenv("UR3E_ENABLE_MOTION") == "YES",
            "capabilities": {
                "rtde_motion_control": True,
                "gripper_control": False,
                "pick_place": False,
            },
        }

    @staticmethod
    def validate_robot_task_sides(command: dict) -> bool:
        """Reject any task that moves a piece not belonging to the robot."""
        human_side = command.get("humanSide")
        robot_side = command.get("robotSide")
        side = command.get("side")
        piece = command.get("piece")
        captured = command.get("capturedPiece")
        if human_side not in ("r", "b") or robot_side not in ("r", "b"):
            raise ValueError("Robot task thiếu humanSide/robotSide hợp lệ")
        if robot_side == human_side:
            raise ValueError("humanSide và robotSide không được trùng nhau")
        if side != robot_side:
            raise ValueError("Robot task side không khớp robotSide")
        if not isinstance(piece, str) or not piece or piece[0] != robot_side:
            raise ValueError("Từ chối task: quân nguồn không thuộc phe robot")
        if captured is not None and (not isinstance(captured, str) or not captured or captured[0] != human_side):
            raise ValueError("Từ chối task: capturedPiece phải thuộc phe người chơi")
        return True

    def arm(self) -> dict:
        """Open RTDE Control only after the server ARM handshake and motion gates."""
        status = self.readiness()
        if not status["ready"]:
            raise RuntimeError("Robot interlock chưa sẵn sàng: " + "; ".join(status["reasons"]))
        if self.armed:
            return {"armed": True, "robot_ip": self.ip, "capabilities": status["capabilities"]}
        try:
            from rtde_control import RTDEControlInterface
        except ImportError as exc:
            raise RuntimeError("Thiếu ur-rtde RTDEControl module; cài requirements-robot.txt") from exc

        control_cfg = self.cfg.get("control", {}) or {}
        mode = str(control_cfg.get("mode", "remote_control")).lower()
        frequency = float((self.cfg.get("connection", {}) or {}).get("frequency_hz", 500.0))
        control = None
        try:
            if mode == "external_control_urcapx":
                flags = getattr(RTDEControlInterface, "FLAG_USE_EXT_UR_CAP", None)
                if flags is None:
                    raise RuntimeError("Bản ur-rtde đang cài không có FLAG_USE_EXT_UR_CAP")
                ext = control_cfg.get("external_control", {}) or {}
                control = RTDEControlInterface(self.ip, frequency, flags, int(ext.get("ur_cap_port", 50002)))
            elif mode == "remote_control":
                control = RTDEControlInterface(self.ip, frequency)
            else:
                raise RuntimeError("control.mode không được hỗ trợ")
        except Exception:
            if control is not None:
                try:
                    control.disconnect()
                except Exception:
                    pass
            raise

        self.rtde_c = control
        self.armed = True
        return {
            "armed": True,
            "robot_ip": self.ip,
            "control_mode": mode,
            "capabilities": {"rtde_motion_control": True, "gripper_control": False, "pick_place": False},
        }

    def disarm(self) -> dict:
        if self.task_lock.locked():
            raise RuntimeError("Không thể DISARM khi đang thực hiện task")
        self.armed = False
        if self.rtde_c is not None:
            try:
                self.rtde_c.stopScript()
            except Exception:
                pass
            try:
                disconnect = getattr(self.rtde_c, "disconnect", None)
                if callable(disconnect):
                    disconnect()
            except Exception:
                pass
        self.rtde_c = None
        return {"armed": False, "robot_ip": self.ip}

    def _validate_pose(self, pose: Sequence[float], label: str) -> None:
        if not all(math.isfinite(float(v)) for v in pose):
            raise ValueError(f"{label} có tọa độ không hữu hạn")
        validate_pose_in_workspace(pose, self.cfg.get("motion", {}).get("workspace", {}) or {}, label)

    def _move_l(self, pose: Sequence[float], label: str) -> None:
        if not self.armed or self.rtde_c is None:
            raise RuntimeError("UR3e chưa ARM; từ chối moveL")
        self._validate_pose(pose, label)
        motion = self.cfg.get("motion", {}) or {}
        speed = float(motion.get("speed_m_s", 0.01))
        accel = float(motion.get("acceleration_m_s2", 0.03))
        if not (0.005 <= speed <= 0.05 and 0.01 <= accel <= 0.15):
            raise ValueError("Giới hạn commissioning: speed 0.005..0.05 m/s; acceleration 0.01..0.15 m/s²")
        ok = self.rtde_c.moveL([float(v) for v in pose], speed, accel)
        if ok is False:
            raise RuntimeError(f"UR3e moveL thất bại tại bước {label}")

    def execute_move(self, command: dict, report=None):
        """Reject chess Pick & Place because this build has no end-effector driver."""
        self.validate_robot_task_sides(command)
        raise RuntimeError(
            "HARDWARE_PICK_PLACE_DISABLED: V6 motion-only đã gỡ toàn bộ HITBOT/Tool DO control. "
            "Robot chỉ có thể đọc trạng thái/mở kênh RTDE Control; chưa thể gắp, nhả hoặc hoàn tất nước đi vật lý."
        )

    def stop_motion(self) -> None:
        """Best-effort software stop; never substitutes for a safety-rated E-stop."""
        if self.rtde_c is not None:
            try:
                self.rtde_c.stopL(0.5)
            except Exception:
                pass

    def close(self) -> None:
        if self.task_lock.locked():
            self.stop_motion()
        try:
            if self.armed and not self.task_lock.locked():
                self.disarm()
        except Exception:
            pass
        self._close_receive()
