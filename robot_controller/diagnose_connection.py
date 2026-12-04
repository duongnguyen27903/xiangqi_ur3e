"""Read-only network and Dashboard Server diagnostics for a Universal Robot.

This script opens TCP sockets and sends only Dashboard read/query commands.
It does not upload a program, change modes, set outputs, or move the robot.
"""
from __future__ import annotations

import argparse
import socket

PORTS = {
    29999: "Dashboard Server / Robot API (if enabled)",
    30001: "Primary client interface",
    30002: "Secondary client interface",
    30003: "Realtime client interface",
    30004: "RTDE",
}
DASHBOARD_QUERIES = (
    "PolyscopeVersion",
    "robotmode",
    "safetystatus",
    "is in remote control",
)


def check(ip: str, timeout: float = 2.0):
    results = []
    for port, label in PORTS.items():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((ip, port))
            results.append((port, True, label))
        except OSError as exc:
            results.append((port, False, f"{label}: {exc}"))
        finally:
            sock.close()
    return results


def dashboard_query(ip: str, command: str, timeout: float = 2.0) -> str:
    """Query one read-only Dashboard Server command on a fresh connection."""
    with socket.create_connection((ip, 29999), timeout=timeout) as sock:
        sock.settimeout(timeout)
        try:
            greeting = sock.recv(4096).decode("utf-8", errors="replace").strip()
        except socket.timeout:
            greeting = "(no greeting)"
        sock.sendall((command.strip() + "\n").encode("ascii"))
        try:
            response = sock.recv(4096).decode("utf-8", errors="replace").strip()
        except socket.timeout:
            response = "(query timed out)"
    return f"{greeting} | {response}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read-only UR controller network diagnostic")
    parser.add_argument("--ip", default="192.168.1.2")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args()
    print(f"Checking UR controller {args.ip} (NO motion or I/O commands will be sent)\n")
    results = check(args.ip, args.timeout)
    for port, ok, detail in results:
        print(f"{'OPEN ' if ok else 'CLOSED'} TCP/{port}: {detail}")
    if any(port == 29999 and ok for port, ok, _ in results):
        print("\nDashboard Server read-only queries:")
        for command in DASHBOARD_QUERIES:
            try:
                print(f"  {command}: {dashboard_query(args.ip, command, args.timeout)}")
            except OSError as exc:
                print(f"  {command}: unavailable ({exc})")
    print("\nNo program, mode, digital output or robot motion command was sent.")
