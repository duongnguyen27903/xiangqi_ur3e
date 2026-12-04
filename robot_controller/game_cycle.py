"""Local game-to-cycle contract; no network dispatch or route authorization.

Call only from a trusted in-process game integration, after game rules and
turn checks. The supplied logical board is not independent physical evidence.
HardwareCycle retains its commissioned-route and observation requirements.
"""
import re


def _board(value):
    if not isinstance(value, list) or len(value) != 10:
        raise ValueError('Board must have ten rows')
    for row in value:
        if not isinstance(row, list) or len(row) != 9:
            raise ValueError('Board must have nine columns')
        if any(p is not None and (not isinstance(p, str) or not re.fullmatch(r'[rb]_[kanbrcp]', p)) for p in row):
            raise ValueError('Unknown or invalid piece on logical board')
    return [row.copy() for row in value]


def _position(value):
    if not isinstance(value, dict):
        raise ValueError('Invalid game position')
    r, c = value.get('r'), value.get('c')
    if type(r) is not int or type(c) is not int or not (0 <= r < 10 and 0 <= c < 9):
        raise ValueError('Invalid game coordinates')
    return r, c, f'{chr(65+r)}{c}'


def decode_move(command, board, revision):
    """Check contract, logical occupancy and expected result, not physical safety."""
    if not isinstance(command, dict) or command.get('type') != 'ROBOT_EXECUTE_MOVE':
        raise ValueError('Invalid game task')
    task = command.get('taskId')
    if not isinstance(task, str) or not task.strip():
        raise ValueError('Missing task identifier')
    if type(revision) is not int or revision < 0 or type(command.get('revision')) is not int or command['revision'] != revision:
        raise ValueError('Stale game revision')
    if command.get('operation') != 'PICK_AND_PLACE' or command.get('capturedPiece') is not None:
        raise ValueError('Capture is not commissioned')
    sr, sc, source = _position(command.get('from'))
    dr, dc, destination = _position(command.get('to'))
    if source == destination:
        raise ValueError('Source equals destination')
    current = _board(board)
    side = command.get('side')
    if side not in ('r', 'b') or command.get('robotSide') != side or command.get('humanSide') not in ('r', 'b') or command['humanSide'] == side:
        raise ValueError('Invalid side assignment')
    piece = current[sr][sc]
    if piece is None or piece != command.get('piece') or not piece.startswith(side+'_'):
        raise ValueError('Source piece mismatch')
    if current[dr][dc] is not None:
        raise ValueError('Destination occupied')
    current[sr][sc] = None
    current[dr][dc] = piece
    if current != _board(command.get('expectedBoard')):
        raise ValueError('Expected board mismatch')
    return source, destination


def execute_game_move(cycle, command, board, revision, *, confirmed, publishing=False):
    """Use exactly the same supervised hardware entry as the local dashboard.

    No server message handler is registered here. No game state is mutated.
    A blocked/stopped cycle must never be reported as a successful game move.
    """
    source, destination = decode_move(command, board, revision)
    report = cycle.run(source, destination, confirmed=confirmed, publishing=publishing)
    success = (report.get('status') == 'complete' and report.get('completed') is True
               and report.get('home_reached') is True)
    return {'taskId': command['taskId'], 'revision': revision,
            'source': source, 'destination': destination, 'success': success,
            'cycle': report}
