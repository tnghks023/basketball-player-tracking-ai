# -*- coding: utf-8 -*-
import argparse
import json
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Click 4 court corners for top-down view.")
    parser.add_argument("--input", type=Path, default=Path("input/input.mp4"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("config/court_points.json"),
    )
    parser.add_argument("--court-width", type=int, default=600)
    parser.add_argument("--court-height", type=int, default=450)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input video not found: {args.input}")

    cap = cv2.VideoCapture(str(args.input))
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError(f"Could not read first frame from: {args.input}")

    points: list[list[int]] = []
    display = frame.copy()
    window_name = "Court calibration: click TL, TR, BR, BL. Press R reset, S save, ESC quit."

    def redraw() -> None:
        nonlocal display
        display = frame.copy()

        for index, point in enumerate(points):
            x, y = point
            cv2.circle(display, (x, y), 8, (0, 140, 255), -1)
            cv2.putText(
                display,
                str(index + 1),
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if len(points) >= 2:
            for index in range(1, len(points)):
                cv2.line(
                    display,
                    tuple(points[index - 1]),
                    tuple(points[index]),
                    (0, 140, 255),
                    2,
                )

        if len(points) == 4:
            cv2.line(display, tuple(points[3]), tuple(points[0]), (0, 140, 255), 2)

        cv2.putText(
            display,
            "Click order: top-left, top-right, bottom-right, bottom-left",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            "S: save | R: reset | ESC: quit",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([int(x), int(y)])
            redraw()

    redraw()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            print("[INFO] Calibration canceled.")
            break

        if key in (ord("r"), ord("R")):
            points.clear()
            redraw()
            print("[INFO] Points reset.")

        if key in (ord("s"), ord("S")):
            if len(points) != 4:
                print("[WARN] Click exactly 4 points before saving.")
                continue

            args.output.parent.mkdir(parents=True, exist_ok=True)
            config = {
                "note": "source_points order: top-left, top-right, bottom-right, bottom-left",
                "source_points": points,
                "court_width": args.court_width,
                "court_height": args.court_height,
            }

            with args.output.open("w", encoding="utf-8") as file:
                json.dump(config, file, indent=2)

            print(f"[INFO] Saved court points to: {args.output}")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

