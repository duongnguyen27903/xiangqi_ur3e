"""High-recall Ultralytics YOLO adapter for Xiangqi piece localization.

The detector deliberately favours finding piece positions over perfect class
identity. Small 'chessboard' detections are retained as unknown-piece boxes;
a large board box is discarded. This module never controls the robot.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MODEL_CLASS_TO_PIECE_CODE = {
    "black_advisor": "b_a", "black_cannon": "b_c", "black_chariot": "b_r",
    "black_elephant": "b_b", "black_general": "b_k", "black_horse": "b_n",
    "black_pawn": "b_p", "red_advisor": "r_a", "red_cannon": "r_c",
    "red_chariot": "r_r", "red_elephant": "r_b", "red_general": "r_k",
    "red_horse": "r_n", "red_pawn": "r_p",
}


@dataclass(frozen=True)
class PieceDetection:
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    class_id: int = -1
    source: str = "yolo"

    @property
    def center_uv(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @property
    def piece_code(self) -> str | None:
        return MODEL_CLASS_TO_PIECE_CODE.get(self.class_name.strip().lower())

    @property
    def is_unclassified(self) -> bool:
        return self.piece_code is None


class YoloPieceDetector:
    def __init__(
        self,
        weights_path: str,
        confidence: float = 0.12,
        image_size: int = 640,
        exclude_classes: Iterable[str] = (),
        *,
        augment: bool = True,
        iou: float = 0.60,
        max_det: int = 128,
    ):
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy YOLO weights: {path}. Đặt model tại "
                "models/xiangqi_piece_yolo.pt."
            )
        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError(
                "Chưa cài ultralytics. Chạy setup_once.bat một lần."
            ) from exc

        self.model = YOLO(str(path))
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.exclude_classes = {str(x).strip().lower() for x in exclude_classes}
        self.augment = bool(augment)
        self.iou = float(iou)
        self.max_det = int(max_det)
        names = self.model.names
        values = list(names.values()) if isinstance(names, dict) else list(names)
        self.model_names = [str(x) for x in values]
        missing = sorted(set(MODEL_CLASS_TO_PIECE_CODE) - set(self.model_names))
        if missing:
            raise ValueError("Checkpoint thiếu class Xiangqi: " + ", ".join(missing))

    @staticmethod
    def _is_piece_sized_chessboard_box(xyxy, image_shape) -> bool:
        """Retain a small box mislabeled as 'chessboard' as unknown position."""
        h, w = image_shape[:2]
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        area_ratio = (bw * bh) / max(1.0, float(w * h))
        aspect = bw / max(1e-6, bh)
        return bw >= 12 and bh >= 12 and area_ratio <= 0.18 and 0.55 <= aspect <= 1.8

    def detect(self, color_bgr) -> list[PieceDetection]:
        """Run low-threshold, augmented inference to raise recall.

        Lower confidence and TTA can increase false positives. Temporal
        confirmation and circular proposals are applied downstream; never use
        raw detections as an actuation trigger.
        """
        results = self.model.predict(
            source=color_bgr,
            conf=self.confidence,
            imgsz=self.image_size,
            iou=self.iou,
            max_det=self.max_det,
            augment=self.augment,
            agnostic_nms=True,
            verbose=False,
        )
        detections: list[PieceDetection] = []
        if not results:
            return detections
        result = results[0]
        if result.boxes is None:
            return detections
        names = result.names
        for box in result.boxes:
            xyxy = tuple(float(v) for v in box.xyxy[0].detach().cpu().tolist())
            conf = float(box.conf[0].detach().cpu().item())
            cls_id = int(box.cls[0].detach().cpu().item())
            class_name = str(names.get(cls_id, cls_id) if isinstance(names, dict) else names[cls_id])
            class_key = class_name.strip().lower()
            if class_key in self.exclude_classes:
                continue
            if class_key == "chessboard":
                if self._is_piece_sized_chessboard_box(xyxy, color_bgr.shape):
                    class_name = "unknown_piece"
                else:
                    continue
            detections.append(PieceDetection(
                class_name=class_name,
                confidence=conf,
                bbox_xyxy=xyxy,
                class_id=cls_id,
                source="yolo",
            ))
        return detections
