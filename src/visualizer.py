# -*- coding: utf-8 -*-
from collections import defaultdict, deque
from typing import Deque

import cv2
import numpy as np

from ball_tracker import BallDetection
from court_mapper import CourtMapper
from tracker import PlayerDetection


class TrackingVisualizer:
    """Draw player and ball tracking information."""

    def __init__(self, trail_length: int = 60) -> None:
        self.trail_length = trail_length
        self.player_trails: dict[int, Deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )
        self.topdown_player_trails: dict[int, Deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )
        self.ball_trail: Deque[tuple[int, int]] = deque(maxlen=trail_length)
        self.topdown_ball_trail: Deque[tuple[int, int]] = deque(maxlen=trail_length)

    def draw_frame(
        self,
        frame: np.ndarray,
        players: list[PlayerDetection],
        ball: BallDetection | None,
    ) -> np.ndarray:
        """Draw light annotations on the original video frame."""
        output = frame.copy()

        for player in players:
            color = self._color_for_id(player.track_id)
            foot_point = player.foot_point
            self.player_trails[player.track_id].append(foot_point)

            self._draw_polyline(output, list(self.player_trails[player.track_id]), color)

            cv2.rectangle(output, (player.x1, player.y1), (player.x2, player.y2), color, 2)
            cv2.circle(output, foot_point, 6, color, -1)
            cv2.circle(output, foot_point, 8, (255, 255, 255), 2)
            cv2.putText(
                output,
                f"ID {player.track_id}",
                (player.x1, max(20, player.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        if ball is not None:
            ball_point = ball.center_point
            self.ball_trail.append(ball_point)
            self._draw_polyline(output, list(self.ball_trail), (0, 140, 255))
            cv2.rectangle(output, (ball.x1, ball.y1), (ball.x2, ball.y2), (0, 140, 255), 2)
            cv2.circle(output, ball_point, 5, (0, 140, 255), -1)
            cv2.putText(
                output,
                f"BALL {ball.confidence:.2f}",
                (ball.x1, max(20, ball.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 140, 255),
                2,
                cv2.LINE_AA,
            )

        return output

    def draw_topdown(
        self,
        mapper: CourtMapper,
        players: list[PlayerDetection],
        ball: BallDetection | None,
    ) -> np.ndarray:
        """Draw player dots and ball movement on a top-down court."""
        canvas = mapper.create_court_canvas()

        for player in players:
            topdown_point = mapper.map_point(player.foot_point)
            if topdown_point is None:
                continue

            color = self._color_for_id(player.track_id)
            self.topdown_player_trails[player.track_id].append(topdown_point)
            self._draw_polyline(
                canvas,
                list(self.topdown_player_trails[player.track_id]),
                color,
                max_thickness=3,
            )

            cv2.circle(canvas, topdown_point, 8, color, -1)
            cv2.circle(canvas, topdown_point, 10, (255, 255, 255), 2)
            cv2.putText(
                canvas,
                str(player.track_id),
                (topdown_point[0] + 10, topdown_point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if ball is not None:
            topdown_ball = mapper.map_point(ball.center_point)
            if topdown_ball is not None:
                self.topdown_ball_trail.append(topdown_ball)
                self._draw_polyline(
                    canvas,
                    list(self.topdown_ball_trail),
                    (0, 140, 255),
                    max_thickness=4,
                )
                cv2.circle(canvas, topdown_ball, 7, (0, 140, 255), -1)
                cv2.circle(canvas, topdown_ball, 10, (255, 255, 255), 2)

        return canvas

    def draw_side_by_side(
        self,
        frame: np.ndarray,
        mapper: CourtMapper,
        players: list[PlayerDetection],
        ball: BallDetection | None,
    ) -> np.ndarray:
        """Create final output: original annotated video + top-down court."""
        annotated = self.draw_frame(frame, players, ball)
        topdown = self.draw_topdown(mapper, players, ball)

        target_h = annotated.shape[0]
        topdown_w = int(topdown.shape[1] * (target_h / topdown.shape[0]))
        topdown_resized = cv2.resize(topdown, (topdown_w, target_h))

        return np.hstack([annotated, topdown_resized])

    @staticmethod
    def _draw_polyline(
        frame: np.ndarray,
        points: list[tuple[int, int]],
        color: tuple[int, int, int],
        max_thickness: int = 4,
    ) -> None:
        if len(points) < 2:
            return

        for index in range(1, len(points)):
            thickness = int(1 + max_thickness * (index / len(points)))
            cv2.line(frame, points[index - 1], points[index], color, thickness)

    @staticmethod
    def _color_for_id(track_id: int) -> tuple[int, int, int]:
        rng = np.random.default_rng(track_id)
        color = rng.integers(80, 255, size=3)
        return int(color[0]), int(color[1]), int(color[2])

