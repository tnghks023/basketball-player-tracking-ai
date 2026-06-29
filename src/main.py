# -*- coding: utf-8 -*-
import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from ball_tracker import extract_best_ball_detection
from court_mapper import CourtMapper
from tracker import extract_player_detections
from visualizer import TrackingVisualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3x3 basketball top-down player and ball tracking"
    )
    parser.add_argument("--input", type=Path, default=Path("input/input.mp4"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/basketball_topdown_tracking.mp4"),
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
    )
    parser.add_argument(
        "--court-config",
        type=Path,
        default=Path("config/court_points.json"),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, 0, cpu. auto uses CUDA GPU 0 when available, otherwise CPU.",
    )
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--ball-conf", type=float, default=0.12)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="YOLO inference image size. Higher values can help small ball detection.",
    )
    parser.add_argument("--trail-length", type=int, default=60)
    return parser.parse_args()


def resolve_device(device_arg: str) -> str | int:
    device_text = str(device_arg).strip().lower()

    if device_text == "auto":
        if torch.cuda.is_available():
            print(f"[INFO] CUDA available: {torch.cuda.get_device_name(0)}")
            return 0

        print("[WARN] CUDA is not available. Falling back to CPU.")
        return "cpu"

    if device_text == "cpu":
        return "cpu"

    if device_text.isdigit():
        if torch.cuda.is_available():
            return int(device_text)

        print(f"[WARN] CUDA device '{device_arg}' was requested but CUDA is unavailable.")
        print("[WARN] Falling back to CPU.")
        return "cpu"

    return device_arg


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input video not found: {args.input}\n"
            "Put your video at input/input.mp4 and run again."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0:
        fps = 30.0

    mapper = CourtMapper(args.court_config, width, height)
    if mapper.using_fallback_points:
        print("[WARN] Court points are not calibrated.")
        print(f"[WARN] Edit {args.court_config} for accurate top-down mapping.")

    side_panel_width = int(mapper.court_width * (height / mapper.court_height))
    output_size = (width + side_panel_width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.output), fourcc, fps, output_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {args.output}")

    print("[INFO] Basketball top-down tracking started")
    print(f"[INFO] Input video : {args.input}")
    print(f"[INFO] Output video: {args.output}")
    print(f"[INFO] Model       : {args.model}")
    print(f"[INFO] Tracker     : {args.tracker}")
    print(f"[INFO] Device      : {device}")
    print(f"[INFO] Output size : {output_size[0]}x{output_size[1]}")
    print(f"[INFO] Image size  : {args.imgsz}")

    model = YOLO(args.model)
    visualizer = TrackingVisualizer(trail_length=args.trail_length)

    start_time = time.time()
    processed_frames = 0
    unique_player_ids: set[int] = set()
    ball_frames = 0

    # COCO class 0 = person, class 32 = sports ball.
    # Use the lower threshold for YOLO so small ball candidates are not removed
    # before ball-specific filtering. Player filtering is handled separately.
    model_conf = min(args.conf, args.ball_conf)

    results = model.track(
        source=str(args.input),
        stream=True,
        persist=True,
        tracker=args.tracker,
        classes=[0, 32],
        conf=model_conf,
        imgsz=args.imgsz,
        device=device,
        verbose=False,
    )

    for result in results:
        frame = result.orig_img
        players = extract_player_detections(result, min_confidence=args.conf)
        ball = extract_best_ball_detection(result, min_confidence=args.ball_conf)

        for player in players:
            unique_player_ids.add(player.track_id)

        if ball is not None:
            ball_frames += 1

        output_frame = visualizer.draw_side_by_side(frame, mapper, players, ball)
        writer.write(output_frame)

        processed_frames += 1
        if processed_frames == 1 or processed_frames % 30 == 0:
            print(
                "[INFO] "
                f"frame {processed_frames}/{total_frames or '?'} | "
                f"players: {len(players)} | "
                f"unique IDs: {len(unique_player_ids)} | "
                f"ball detected: {'yes' if ball else 'no'}"
            )

    writer.release()

    elapsed = time.time() - start_time
    avg_fps = processed_frames / elapsed if elapsed > 0 else 0

    print("[INFO] Tracking finished")
    print(f"[INFO] Processed frames : {processed_frames}")
    print(f"[INFO] Unique player IDs: {len(unique_player_ids)}")
    print(f"[INFO] Ball frames      : {ball_frames}")
    print(f"[INFO] Elapsed time     : {elapsed:.2f} sec")
    print(f"[INFO] Average speed    : {avg_fps:.2f} FPS")
    print(f"[INFO] Saved video      : {args.output}")


if __name__ == "__main__":
    main()
