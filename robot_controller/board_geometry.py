"""Board-to-base mapping built only from measured TCP calibration points.

All distances are SI units (metres). No coordinates are guessed by this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt, isfinite
from typing import Sequence


def _vec3(value: Sequence[float], name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly 3 numbers")
    out = tuple(float(v) for v in value)
    if not all(isfinite(v) and abs(v) < 1000 for v in out):
        raise ValueError(f"{name} contains an invalid coordinate")
    return out  # type: ignore[return-value]


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _scale(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def _cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def _norm(a): return sqrt(_dot(a, a))
def _unit(a, name):
    n = _norm(a)
    if n < 1e-6:
        raise ValueError(f"{name} is degenerate; recalibrate the three board points")
    return _scale(a, 1.0 / n)


@dataclass(frozen=True)
class BoardGeometry:
    p00: tuple[float, float, float]
    col_step: tuple[float, float, float]
    row_step: tuple[float, float, float]
    normal: tuple[float, float, float]
    orientation: tuple[float, float, float]

    @classmethod
    def from_calibration(cls, data: dict, normal_sign: int = 1) -> "BoardGeometry":
        if normal_sign not in (-1, 1):
            raise ValueError("normal_sign must be -1 or +1")
        p00_pose = data.get("p00_tcp_pose_m_rad")
        p08_pose = data.get("p08_tcp_pose_m_rad")
        p90_pose = data.get("p90_tcp_pose_m_rad")
        for label, pose in (("p00_tcp_pose_m_rad", p00_pose), ("p08_tcp_pose_m_rad", p08_pose), ("p90_tcp_pose_m_rad", p90_pose)):
            if not isinstance(pose, (list, tuple)) or len(pose) != 6:
                raise ValueError(f"Calibration {label} must be a 6-value TCP pose in metres/radians")
        poses = (p00_pose, p08_pose, p90_pose)
        rotations = []
        for label, pose in zip(("p00", "p08", "p90"), poses):
            rotation = tuple(float(v) for v in pose[3:6])
            if not all(isfinite(v) and abs(v) < 10 for v in rotation):
                raise ValueError(f"{label} TCP orientation is invalid; expected rotation vector in radians")
            rotations.append(rotation)
        # Three points must be captured with the same active TCP orientation.
        # A small tolerance allows teach-pendant jogging/RTDE measurement noise.
        reference_rotation = rotations[0]
        for label, rotation in zip(("p08", "p90"), rotations[1:]):
            if max(abs(rotation[i] - reference_rotation[i]) for i in range(3)) > 0.03:
                raise ValueError(
                    f"TCP orientation at {label} differs from P00 by more than 0.03 rad; "
                    "re-capture all three calibration points with the same tool orientation"
                )
        p00 = _vec3(p00_pose[:3], "p00 position")
        p08 = _vec3(p08_pose[:3], "p08 position")
        p90 = _vec3(p90_pose[:3], "p90 position")
        col_step = _scale(_sub(p08, p00), 1.0 / 8.0)
        row_step = _scale(_sub(p90, p00), 1.0 / 9.0)
        normal = _scale(_unit(_cross(col_step, row_step), "board normal"), float(normal_sign))
        orientation = reference_rotation
        # Reject obviously bad point captures (roughly 5 mm–100 mm per grid interval).
        if not (0.005 <= _norm(col_step) <= 0.100):
            raise ValueError(f"Measured column spacing {_norm(col_step):.4f}m is implausible")
        if not (0.005 <= _norm(row_step) <= 0.100):
            raise ValueError(f"Measured row spacing {_norm(row_step):.4f}m is implausible")
        return cls(p00, col_step, row_step, normal, orientation)

    def cell_pose(self, row: int, col: int, normal_offset_m: float = 0.0) -> list[float]:
        if not (0 <= int(row) < 10 and 0 <= int(col) < 9):
            raise ValueError(f"Board cell out of range: row={row}, col={col}")
        p = _add(self.p00, _add(_scale(self.col_step, int(col)), _scale(self.row_step, int(row))))
        p = _add(p, _scale(self.normal, float(normal_offset_m)))
        return [*p, *self.orientation]


def validate_pose_in_workspace(pose: Sequence[float], workspace: dict, label: str) -> None:
    if not isinstance(pose, (list, tuple)) or len(pose) != 6:
        raise ValueError(f"{label} must be a 6-value TCP pose")
    minimum = workspace.get("min_base_m")
    maximum = workspace.get("max_base_m")
    if minimum is None or maximum is None:
        raise ValueError("workspace.min_base_m and workspace.max_base_m must be measured/configured before enabling motion")
    lo = _vec3(minimum, "workspace.min_base_m")
    hi = _vec3(maximum, "workspace.max_base_m")
    for axis, value in zip("xyz", pose[:3]):
        idx = "xyz".index(axis)
        if not lo[idx] <= float(value) <= hi[idx]:
            raise ValueError(f"{label} {axis}={float(value):.4f}m is outside configured workspace [{lo[idx]:.4f}, {hi[idx]:.4f}]m")
