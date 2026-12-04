"""Capture board-to-base calibration points via READ-ONLY RTDE.

The script does not move the robot and does not write any digital output.
You manually jog the active TCP to the 3 specified board positions, then press Enter.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only capture of chessboard calibration poses")
    parser.add_argument("--ip", default=None, help="UR3e IP; default: UR3E_IP from robot_controller/.env.robot, then config robot.ip")
    parser.add_argument("--config", default="config/ur3e_real.yaml", help="Local robot config to update")
    parser.add_argument("--output", default=None, help="Optional separate calibration YAML output")
    args = parser.parse_args()

    if not args.ip:
        try:
            from dotenv import load_dotenv
            load_dotenv("robot_controller/.env.robot", override=False)
        except Exception:
            pass
    robot_ip = args.ip or __import__("os").getenv("UR3E_IP")
    if not robot_ip:
        cfg_hint = Path(args.config)
        if cfg_hint.is_file():
            cfg_data = yaml.safe_load(cfg_hint.read_text(encoding="utf-8")) or {}
            robot_ip = (cfg_data.get("robot", {}) or {}).get("ip")
    robot_ip = robot_ip or "192.168.1.10"

    try:
        from rtde_receive import RTDEReceiveInterface
    except ImportError as exc:
        raise SystemExit("Missing ur-rtde: python -m pip install -r requirements-robot.txt") from exc

    print("READ-ONLY capture. No robot motion or I/O command will be sent.")
    print("Use approved pendant jogging/Freedrive procedures; keep E-stop accessible.")
    print("Set the active TCP at the intended grasp point at board-plane height.")
    print("Capture P00, P08, P90 with the SAME TCP orientation and height.")

    print(f"Connecting READ-ONLY RTDE Receive to {robot_ip}")
    receiver = RTDEReceiveInterface(robot_ip)
    points = {}
    prompts = [
        ("p00_tcp_pose_m_rad", "P00 = row 0, col 0 (top-left intersection)"),
        ("p08_tcp_pose_m_rad", "P08 = row 0, col 8 (top-right intersection)"),
        ("p90_tcp_pose_m_rad", "P90 = row 9, col 0 (bottom-left intersection)"),
    ]
    try:
        for key, label in prompts:
            input(f"\nJog the active TCP to {label}. Press Enter to read RTDE pose...")
            pose = [float(v) for v in receiver.getActualTCPPose()]
            if len(pose) != 6 or not all(math.isfinite(v) for v in pose):
                raise RuntimeError("RTDE returned an invalid TCP pose")
            points[key] = pose
            print(f"{key}: {pose}")
    finally:
        disconnect = getattr(receiver, "disconnect", None)
        if callable(disconnect):
            disconnect()

    if args.output:
        out = Path(args.output).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump({"normal_sign": 1, **points}, sort_keys=False), encoding="utf-8")
        print(f"Saved calibration candidate: {out}")
    else:
        cfg_path = Path(args.config).resolve()
        if not cfg_path.is_file():
            raise SystemExit(f"Config not found: {cfg_path}. Copy config/ur3e_real.example.yaml first.")
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        data.setdefault("calibration", {}).update(points)
        cfg_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"Updated calibration fields in: {cfg_path}")

    print("\nIMPORTANT: verify orientation consistency and set calibration.normal_sign to +1 or -1")
    print("so the calculated normal points AWAY from the board. Do not enable motion yet.")


if __name__ == "__main__":
    main()
