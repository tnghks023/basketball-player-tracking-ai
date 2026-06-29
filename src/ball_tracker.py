# -*- coding: utf-8 -*-
from dataclasses import dataclass


SPORTS_BALL_CLASS_ID = 32


@dataclass
class BallDetection:
    """Best basketball candidate in a single frame."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center_point(self) -> tuple[int, int]:
        """Use the center of the ball bounding box as the ball position."""
        cx = int((self.x1 + self.x2) / 2)
        cy = int((self.y1 + self.y2) / 2)
        return cx, cy


def extract_best_ball_detection(result, min_confidence: float = 0.15) -> BallDetection | None:
    """Return the highest-confidence COCO sports ball detection from the frame."""
    boxes = result.boxes

    if boxes is None:
        return None

    xyxy_list = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()

    best_ball: BallDetection | None = None

    for xyxy, class_id, confidence in zip(xyxy_list, class_ids, confidences):
        if class_id != SPORTS_BALL_CLASS_ID or confidence < min_confidence:
            continue

        x1, y1, x2, y2 = xyxy.astype(int).tolist()
        candidate = BallDetection(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=float(confidence),
        )

        if best_ball is None or candidate.confidence > best_ball.confidence:
            best_ball = candidate

    return best_ball

