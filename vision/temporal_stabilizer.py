"""Temporal per-intersection voting for noisy Xiangqi camera predictions.

The old implementation required an identical complete 10x9 matrix for N
consecutive frames. A single classifier flicker or an occluded intersection
reset the whole window, which made longer games fragile. This implementation
votes independently at each intersection and emits UNKNOWN for cells without
sufficient agreement. The game server must still validate a move against the
Xiangqi rules before changing the authoritative game state.
"""

from collections import Counter, deque
import json
import time
from typing import Any, Optional

ROWS = 10
COLS = 9
UNKNOWN = "UNKNOWN"


class TemporalBoardStabilizer:
    def __init__(
        self,
        window_size: int = 7,
        min_votes: int = 4,
        min_ratio: float = 0.55,
        min_known_cells: int = 72,
        republish_seconds: float = 4.0,
    ) -> None:
        self.window_size = max(3, int(window_size))
        self.min_votes = max(2, min(int(min_votes), self.window_size))
        self.min_ratio = float(min_ratio)
        self.min_known_cells = max(1, min(int(min_known_cells), ROWS * COLS))
        self.republish_seconds = max(0.0, float(republish_seconds))
        self.frames = deque(maxlen=self.window_size)
        self.last_published_key: Optional[str] = None
        self.last_published_at = 0.0
        self.sequence = 0

    @staticmethod
    def _validate(board: Any) -> bool:
        return (
            isinstance(board, list)
            and len(board) == ROWS
            and all(isinstance(row, list) and len(row) == COLS for row in board)
        )

    def reset(self) -> None:
        self.frames.clear()
        self.last_published_key = None
        self.last_published_at = 0.0

    def observe(self, board: list[list[Any]], now: Optional[float] = None) -> Optional[dict]:
        if not self._validate(board):
            return None

        normalized = [
            [cell if cell not in ("x", "X", "?") else UNKNOWN for cell in row]
            for row in board
        ]
        self.frames.append(normalized)
        fused: list[list[Any]] = []
        confidence_values = []
        known_cells = 0

        for r in range(ROWS):
            fused_row = []
            for c in range(COLS):
                votes = [frame[r][c] for frame in self.frames if frame[r][c] != UNKNOWN]
                if not votes:
                    winner, count = UNKNOWN, 0
                else:
                    tally = Counter(votes)
                    winner, count = tally.most_common(1)[0]
                ratio = (count / len(votes)) if votes else 0.0
                if count < self.min_votes or ratio < self.min_ratio:
                    winner = UNKNOWN
                else:
                    known_cells += 1
                    confidence_values.append(ratio)
                fused_row.append(winner)
            fused.append(fused_row)

        if known_cells < self.min_known_cells:
            return None

        key = json.dumps(fused, separators=(",", ":"), ensure_ascii=False)
        timestamp = time.monotonic() if now is None else float(now)
        if key == self.last_published_key and timestamp - self.last_published_at < self.republish_seconds:
            return None

        self.sequence += 1
        self.last_published_key = key
        self.last_published_at = timestamp
        confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        return {
            "sequence": self.sequence,
            "board": fused,
            "known_cells": known_cells,
            "unknown_cells": ROWS * COLS - known_cells,
            "confidence": round(confidence, 3),
            "window_frames": len(self.frames),
        }
