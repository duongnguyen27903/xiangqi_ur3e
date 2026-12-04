# UR3e RTDE – retained integration foundation (V7 Lite)

This retained V6 adapter deliberately removes the HITBOT Z-EFG-R driver and every RTDE Tool I/O write path. There is no `RTDEIOInterface`, no Tool DO actuation, no open/close command, and no capture-bin handling.

## What remains

- `ur3e_rtde_adapter.py`: RTDE Receive, motion-readiness checks, separate ARM/DISARM handshake, strict robot-side task validation and a disabled Pick & Place guard.
- `robot_client.py`: WebSocket client for `ROBOT_READY`, ARM/DISARM, stop and task messages.
- `board_geometry.py`, `calibrate_board.py`, `validate_board_geometry.py`: board frame calibration and read-only TCP measurement.

## Current capability contract

The client reports:

```json
{
  "rtde_motion_control": true,
  "gripper_control": false,
  "pick_place": false
}
```

`ready=true` means only that the motion-channel commissioning gates are satisfied. It does **not** mean the robot can play a physical Xiangqi move. `GameManager` blocks hardware chess tasks when `pick_place=false`.

The adapter rejects any direct `ROBOT_EXECUTE_MOVE` command with `HARDWARE_PICK_PLACE_DISABLED`. This is intentional: moving to a source/destination without gripping and releasing a piece would not be a valid pick-and-place operation.

## Safety gates retained

- Correct PolyScope remote/external-control mode.
- `safety.enable_motion=true` **and** `UR3E_ENABLE_MOTION=YES`.
- `UR3E_CELL_SAFETY_CHECKED=YES` and `UR3E_RISK_ASSESSMENT_DONE=YES`.
- TCP and total tool payload/CoG verified on the pendant.
- Collision review of the full physical tool assembly (gripper body, fingers, camera bracket and cable).
- Normal safety mode, confirmed robot IP, P00/P08/P90 board calibration, measured approach/lift clearance and measured Base-frame workspace AABB.

No gripper-specific wiring, RNM/RNK, Tool DO polarity, external 24V or pulse-count gates remain because this build never commands the gripper or Tool I/O. Mechanical clearance and total payload remain covered by the general tool/collision checks.

## Human / robot side rule

The game server owns the side assignment. Default: `humanSide=r` (Red), `robotSide=b` (Black), `firstTurn=r` (Red). Robot tasks must contain `side == robotSide`, a source `piece` whose code prefix matches `robotSide`, and, when present, a captured piece whose prefix matches `humanSide`.

When Black captures a Red piece, that Red piece is the opponent's captured piece at the destination—not the robot's source piece. The old hardware routine that physically removed captured pieces has been removed with the gripper driver. Physical capture handling is therefore unavailable in this motion-only build.

## Legacy client (not launched or required by V7 Lite)

V7 uses its own read-only RTDE pose acquisition in app.py. The legacy robot client is retained for future integration; do not launch it as part of V7 commissioning.

`connect()` opens RTDE Receive only. ARM opens RTDE Control only after the server handshake and all remaining motion gates. No Tool I/O interface is imported or opened.
