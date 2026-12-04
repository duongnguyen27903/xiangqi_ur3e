"""UR3e robot WebSocket client.

Starts in read-only RTDE mode. The game server must complete its ARM handshake
before this process opens RTDEControl. This build has no RTDE I/O or gripper
driver. It never treats command receipt as execution success.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path

import websocket
import yaml
from dotenv import load_dotenv

from robot_controller.ur3e_rtde_adapter import UR3eRTDEAdapter


class RobotWebSocketClient:
    def __init__(self, adapter: UR3eRTDEAdapter, ws_url: str):
        self.adapter = adapter
        self.ws_url = ws_url
        self.ws = None
        self.send_lock = threading.Lock()
        self.task_lock = threading.Lock()
        self.active_task: str | None = None
        self.stop_event = threading.Event()
        self.health_thread: threading.Thread | None = None
        self.app = None

    def send(self, payload: dict) -> bool:
        ws = self.ws
        if ws is None:
            return False
        try:
            with self.send_lock:
                ws.send(json.dumps(payload, ensure_ascii=False))
            return True
        except Exception:
            return False

    def report(self, task_id: str, phase: str, message: str, progress: int):
        self.send({
            "type": "ROBOT_STATUS", "taskId": task_id,
            "status": phase, "phase": phase,
            "message": message, "progress": int(progress),
        })

    def _send_readiness(self):
        status = self.adapter.read_status()
        readiness = self.adapter.readiness()
        self.send({"type": "ROBOT_READY", **readiness, "status": status})
        print("UR3e readiness:", json.dumps(readiness, ensure_ascii=False))

    def _health_loop(self):
        while not self.stop_event.wait(5.0):
            if self.ws is not None:
                self._send_readiness()

    def _execute(self, command: dict):
        task_id = str(command.get("taskId", "unknown"))
        if not self.task_lock.acquire(blocking=False):
            self.send({"type": "ROBOT_EXECUTION_FAILED", "taskId": task_id,
                       "status": "FAILED", "message": "Robot client đang bận task khác"})
            return
        self.active_task = task_id
        try:
            self.adapter.execute_move(
                command,
                lambda phase, msg, pct: self.report(task_id, phase, msg, pct),
            )
            self.send({"type": "ROBOT_EXECUTION_DONE", "taskId": task_id, "status": "SUCCESS"})
        except Exception as exc:
            traceback.print_exc()
            self.send({"type": "ROBOT_EXECUTION_FAILED", "taskId": task_id,
                       "status": "FAILED", "message": str(exc)})
        finally:
            self.active_task = None
            self.task_lock.release()
            self._send_readiness()

    def on_open(self, ws):
        self.ws = ws
        ws.send(json.dumps({"type": "HELLO", "role": "robot", "client": "ur3e-rtde", "backend": "ur_rtde"}))
        print(f"Connected to Xiangqi server: {self.ws_url}")
        if self.health_thread is None or not self.health_thread.is_alive():
            self.health_thread = threading.Thread(target=self._health_loop, daemon=True)
            self.health_thread.start()

    def on_message(self, ws, raw):
        try:
            data = json.loads(raw)
        except Exception:
            print("Ignored non-JSON server message")
            return
        kind = data.get("type")
        if kind == "WELCOME":
            self._send_readiness()
        elif kind == "ARM_ROBOT_CONTROLLER":
            try:
                result = self.adapter.arm()
                self.send({"type": "ROBOT_ARMED", **result})
            except Exception as exc:
                self.send({"type": "ROBOT_ARM_FAILED", "message": str(exc)})
                self._send_readiness()
        elif kind == "DISARM_ROBOT_CONTROLLER":
            try:
                result = self.adapter.disarm()
                self.send({"type": "ROBOT_DISARMED", **result})
            except Exception as exc:
                self.send({"type": "ROBOT_DISARM_FAILED", "message": str(exc)})
        elif kind == "STOP_ROBOT_MOTION":
            # Best-effort controlled stop; use the physical E-stop for emergency stop.
            try:
                self.adapter.stop_motion()
                self.send({"type": "ROBOT_STATUS", "status": "STOP_REQUESTED", "message": str(data.get("reason", "server request"))})
            except Exception as exc:
                self.send({"type": "ROBOT_STATUS", "status": "STOP_REQUEST_FAILED", "message": str(exc)})
        elif kind == "ROBOT_EXECUTE_MOVE":
            threading.Thread(target=self._execute, args=(data,), daemon=True).start()
        elif kind == "PING":
            self.send({"type": "PONG", "timestamp": int(time.time() * 1000)})

    def on_error(self, _ws, error):
        print("WebSocket error:", error)

    def _disarm_after_task(self):
        while self.task_lock.locked():
            if self.stop_event.wait(0.1):
                break
        if self.adapter.armed and not self.task_lock.locked():
            try:
                self.adapter.disarm()
            except Exception as exc:
                print("Best-effort DISARM after WebSocket loss failed:", exc)

    def on_close(self, _ws, status_code, message):
        self.ws = None
        print("Disconnected from server:", status_code, message)
        # Link loss requests a controlled stop and then a DISARM after the
        # blocking move returns. This is not a safety-rated emergency stop.
        if self.active_task:
            self.adapter.stop_motion()
            threading.Thread(target=self._disarm_after_task, daemon=True).start()
        elif self.adapter.armed:
            threading.Thread(target=self._disarm_after_task, daemon=True).start()

    def run(self):
        while not self.stop_event.is_set():
            app = websocket.WebSocketApp(
                self.ws_url,
                on_open=self.on_open,
                on_message=self.on_message,
                on_error=self.on_error,
                on_close=self.on_close,
            )
            self.app = app
            app.run_forever(ping_interval=15, ping_timeout=8)
            if not self.stop_event.is_set():
                time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description="UR3e RTDE client for Xiangqi robot")
    parser.add_argument("--config", default="config/ur3e_real.yaml")
    parser.add_argument("--env-file", default="robot_controller/.env.robot")
    args = parser.parse_args()

    env_path = Path(args.env_file).resolve()
    if env_path.is_file():
        load_dotenv(env_path, override=True)
    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        example = Path("config/ur3e_real.example.yaml").resolve()
        raise SystemExit(
            f"Robot config not found: {config_path}. Copy {example} to {config_path} and edit it locally."
        )
    with config_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    ip_override = os.getenv("UR3E_IP")
    if ip_override:
        cfg.setdefault("robot", {})["ip"] = ip_override
        runtime_path = config_path.with_name(config_path.stem + ".runtime.yaml")
        runtime_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        config_path = runtime_path
    else:
        runtime_path = None

    adapter = UR3eRTDEAdapter(config_path)
    client = None
    try:
        status = adapter.connect()
        print("RTDE READ-ONLY connection OK:", json.dumps(status, ensure_ascii=False))
        ws_url = os.getenv("XIANGQI_WS_URL", "ws://127.0.0.1:3000/ws")
        client = RobotWebSocketClient(adapter, ws_url)
        client.run()
    except KeyboardInterrupt:
        print("Stopping robot client. Use the physical E-stop for emergency stopping.")
    finally:
        if client:
            client.stop_event.set()
            if client.app:
                try:
                    client.app.close()
                except Exception:
                    pass
        adapter.close()
        if runtime_path and runtime_path.exists():
            try:
                runtime_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
