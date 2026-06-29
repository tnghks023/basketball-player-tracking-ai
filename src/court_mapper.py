# -*- coding: utf-8 -*-
import json
from pathlib import Path

import cv2
import numpy as np


class CourtMapper:
    """Map camera-frame points onto a simple top-down court canvas."""

    def __init__(
        self,
        config_path: Path,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self.config_path = config_path
        self.frame_width = frame_width
        self.frame_height = frame_height

        config = self._load_config(config_path)
        self.court_width = int(config.get("court_width", 600))
        self.court_height = int(config.get("court_height", 450))
        self.source_points = config.get("source_points", [])
        self.using_fallback_points = len(self.source_points) != 4

        if self.using_fallback_points:
            # This fallback lets the project run immediately.
            # Replace it with real court corners for accurate top-down mapping.
            self.source_points = [
                [0, 0],
                [frame_width - 1, 0],
                [frame_width - 1, frame_height - 1],
                [0, frame_height - 1],
            ]

        src = np.array(self.source_points, dtype=np.float32)
        dst = np.array(
            [
                [0, 0],
                [self.court_width - 1, 0],
                [self.court_width - 1, self.court_height - 1],
                [0, self.court_height - 1],
            ],
            dtype=np.float32,
        )
        self.homography = cv2.getPerspectiveTransform(src, dst)

    @staticmethod
    def _load_config(config_path: Path) -> dict:
        if not config_path.exists():
            return {}

        with config_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def map_point(self, point: tuple[int, int] | None) -> tuple[int, int] | None:
        """Convert one image point to court coordinates."""
        if point is None:
            return None

        source = np.array([[[point[0], point[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(source, self.homography)[0][0]
        x = int(np.clip(mapped[0], 0, self.court_width - 1))
        y = int(np.clip(mapped[1], 0, self.court_height - 1))
        return x, y

    def create_court_canvas(self) -> np.ndarray:
        """Draw a clean 3x3 half-court top-down canvas."""
        canvas = np.full(
            (self.court_height, self.court_width, 3),
            fill_value=(38, 48, 42),
            dtype=np.uint8,
        )

        line_color = (215, 225, 220)
        accent = (80, 155, 120)
        thickness = 2

        cv2.rectangle(
            canvas,
            (8, 8),
            (self.court_width - 9, self.court_height - 9),
            line_color,
            thickness,
        )

        # 3x3 uses one hoop and a half-court layout.
        center_x = self.court_width // 2
        hoop_y = 42
        free_throw_y = int(self.court_height * 0.38)

        # Hoop, backboard, paint, free-throw circle, and arc.
        cv2.line(canvas, (center_x - 42, hoop_y - 12), (center_x + 42, hoop_y - 12), line_color, 3)
        cv2.circle(canvas, (center_x, hoop_y), 8, (0, 140, 255), -1)

        key_w = max(130, self.court_width // 4)
        key_top = hoop_y - 8
        key_bottom = free_throw_y + 58
        cv2.rectangle(
            canvas,
            (center_x - key_w // 2, key_top),
            (center_x + key_w // 2, key_bottom),
            accent,
            2,
        )
        cv2.circle(canvas, (center_x, free_throw_y), 58, line_color, 1)
        cv2.ellipse(
            canvas,
            (center_x, hoop_y),
            (int(self.court_width * 0.34), int(self.court_height * 0.52)),
            0,
            18,
            162,
            line_color,
            2,
        )
        cv2.line(
            canvas,
            (8, int(self.court_height * 0.72)),
            (self.court_width - 9, int(self.court_height * 0.72)),
            line_color,
            1,
        )

        cv2.putText(
            canvas,
            "3x3 HALF COURT",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            line_color,
            2,
            cv2.LINE_AA,
        )

        if self.using_fallback_points:
            cv2.putText(
                canvas,
                "UNCALIBRATED",
                (18, self.court_height - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (80, 190, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas
