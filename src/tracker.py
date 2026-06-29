# -*- coding: utf-8 -*-
from dataclasses import dataclass


@dataclass
class PlayerDetection:
    """Information for one tracked player in a single frame."""

    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def foot_point(self) -> tuple[int, int]:
        """Use the bottom-center of the bounding box as the player's foot point."""
        cx = int((self.x1 + self.x2) / 2)
        cy = int(self.y2)
        return cx, cy


def extract_player_detections(
    result,
    min_confidence: float = 0.30,
) -> list[PlayerDetection]:
    """Extract only tracked person boxes from an Ultralytics result."""
    boxes = result.boxes

    if boxes is None or boxes.id is None:
        return []

    detections: list[PlayerDetection] = []

    xyxy_list = boxes.xyxy.cpu().numpy()
    track_ids = boxes.id.cpu().numpy().astype(int)
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()

    for xyxy, track_id, class_id, confidence in zip(
        xyxy_list, track_ids, class_ids, confidences
    ):
        # COCO class 0 is person.
        if class_id != 0 or confidence < min_confidence:
            continue

        x1, y1, x2, y2 = xyxy.astype(int).tolist()
        detections.append(
            PlayerDetection(
                track_id=int(track_id),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=float(confidence),
            )
        )

    return detections
