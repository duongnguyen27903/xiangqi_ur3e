"""Validate measured P00/P08/P90 board geometry using READ-ONLY RTDE poses.

The operator manually jogs the active TCP to known board intersections. This
script only reads actual_TCP_pose; it does not move the robot or write I/O.
"""
from __future__ import annotations
import argparse
import math
import os
from pathlib import Path

import yaml

from robot_controller.board_geometry import BoardGeometry


def resolve_ip(explicit: str | None, config_path: Path) -> str:
    if explicit:
        return explicit
    try:
        from dotenv import load_dotenv
        load_dotenv("robot_controller/.env.robot", override=False)
    except Exception:
        pass
    env_ip = os.getenv("UR3E_IP")
    if env_ip:
        return env_ip
    if config_path.is_file():
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        value = (data.get("robot", {}) or {}).get("ip")
        if value:
            return str(value)
    return "192.168.1.10"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate board geometry using read-only UR3e TCP feedback")
    parser.add_argument("--ip", default=None)
    parser.add_argument("--config", default="config/ur3e_real.yaml")
    parser.add_argument("--cells", default="4,4;9,8", help="Independent grid checks, e.g. 4,4;9,8")
    parser.add_argument("--max-error-mm", type=float, default=8.0)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit(f"Robot config not found: {config_path}. Create it from config/ur3e_real.example.yaml first.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    calibration = config.get("calibration", {}) or {}
    geometry = BoardGeometry.from_calibration(calibration, int(calibration.get("normal_sign", 1)))
    ip = resolve_ip(args.ip, config_path)

    points = []
    for item in args.cells.split(";"):
        row_col = [int(v.strip()) for v in item.split(",")]
        if len(row_col) != 2 or not (0 <= row_col[0] <= 9 and 0 <= row_col[1] <= 8):
            raise SystemExit(f"Invalid grid cell: {item!r}")
        points.append((row_col[0], row_col[1]))

    try:
        from rtde_receive import RTDEReceiveInterface
    except ImportError as exc:
        raise SystemExit("Missing ur-rtde. Install requirements-robot.txt first.") from exc

    print("READ-ONLY board geometry validation. No robot motion or I/O commands will be sent.")
    print(f"UR3e: {ip}")
    print("Use approved teach-pendant/Freedrive procedure. Keep the active TCP orientation and board-plane height the same as calibration.")
    receiver = RTDEReceiveInterface(ip)
    results = []
    try:
        for row, col in points:
            expected = geometry.cell_pose(row, col)
            input(
                f"\nManually place active TCP at grid intersection row={row}, col={col}; "
                "press Enter to read RTDE pose..."
            )
            actual = [float(v) for v in receiver.getActualTCPPose()]
            position_error_mm = math.sqrt(sum((actual[i] - expected[i]) ** 2 for i in range(3))) * 1000.0
            rotation_delta = math.sqrt(sum((actual[i] - expected[i]) ** 2 for i in range(3, 6)))
            passed = position_error_mm <= float(args.max_error_mm)
            result = {
                "row": row, "col": col,
                "expected_tcp_pose_m_rad": expected,
                "actual_tcp_pose_m_rad": actual,
                "position_error_mm": position_error_mm,
                "rotation_vector_component_delta_rad": rotation_delta,
                "pass": passed,
            }
            results.append(result)
            print(f"Cell ({row},{col}): position error={position_error_mm:.2f} mm; "
                  f"rotation-vector component delta={rotation_delta:.4f} rad; "
                  f"{'PASS' if passed else 'CHECK'}")
    finally:
        disconnect = getattr(receiver, "disconnect", None)
        if callable(disconnect):
            disconnect()
    print("\nSummary:")
    print(yaml.safe_dump(results, sort_keys=False))
    if not all(item["pass"] for item in results):
        print("Board geometry validation did not meet the configured tolerance. Re-check P00/P08/P90, TCP datum and normal/orientation.")
    else:
        print("Measured check points are within the configured tolerance. This is still not permission to enable robot motion.")


if __name__ == "__main__":
    main()
