"""
Real-Time Object Detection and Tracking
=========================================
Internship Final Project (Task 4)

Pipeline:
    1. Capture video from a webcam or a video file using OpenCV.
    2. Run a pre-trained YOLO (YOLOv8) model on every frame to detect objects.
    3. Track detected objects across frames using ByteTrack / BoT-SORT
       (SORT-family multi-object trackers built into Ultralytics).
    4. Draw bounding boxes, class labels, confidence scores and a unique
       tracking ID for every object, in real time.
    5. Optionally save the annotated output to a video file.

Author : <your name>
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time object detection and tracking using YOLO + SORT/ByteTrack"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: '0' for default webcam, a path to a video file, "
             "or an RTSP/HTTP stream URL. Default: 0 (webcam).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Path to a YOLO model weights file. Pre-trained models such as "
             "yolov8n.pt / yolov8s.pt / yolov8m.pt are downloaded automatically "
             "on first run. Default: yolov8n.pt (fastest, good for real time).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
        help="Tracking algorithm config. 'bytetrack.yaml' (SORT-family, fast) "
             "or 'botsort.yaml' (SORT + appearance re-ID, more robust, slower).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum detection confidence threshold (0-1). Default: 0.4",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=None,
        help="Restrict detection to specific COCO class IDs, e.g. --classes 0 2 "
             "(0=person, 2=car). Default: all classes.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to run inference on: 'cpu', '0' (first GPU), 'mps', etc. "
             "Default: cpu",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save the annotated output video, e.g. output/result.mp4. "
             "If omitted, output is only displayed, not saved.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a display window (useful for headless servers).",
    )
    return parser.parse_args()


def resolve_source(source: str):
    """Allow '0', '1', etc. to mean a webcam index; otherwise treat as a path/URL."""
    if source.isdigit():
        return int(source)
    return source


def draw_fps(frame, fps: float):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    source = resolve_source(args.source)

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)

    print(f"[INFO] Opening video source: {source}")
    # We let Ultralytics manage the capture loop via model.track(), which
    # internally uses OpenCV's VideoCapture under the hood and runs the
    # selected tracker (ByteTrack/BoT-SORT, both SORT-family algorithms)
    # to assign a persistent ID to every detected object across frames.
    results_generator = model.track(
        source=source,
        conf=args.conf,
        classes=args.classes,
        tracker=args.tracker,
        device=args.device,
        stream=True,        # process frame-by-frame as a generator (real time)
        persist=True,       # keep track IDs alive between frames
        verbose=False,
    )

    writer = None
    prev_time = time.time()

    for result in results_generator:
        frame = result.orig_img  # original BGR frame (numpy array, OpenCV format)

        # result.plot() draws boxes, class labels, confidences and track IDs
        # (Ultralytics automatically includes the track ID label when a
        # tracker is active) directly onto a copy of the frame.
        annotated_frame = result.plot()

        # Compute and overlay real-time FPS
        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        draw_fps(annotated_frame, fps)

        # Print a concise log line per frame: object count + IDs
        if result.boxes is not None and result.boxes.id is not None:
            ids = result.boxes.id.int().tolist()
            classes = [model.names[int(c)] for c in result.boxes.cls.tolist()]
            print(f"[FRAME] Tracked objects: {list(zip(ids, classes))}")

        # Lazily create the video writer once we know the frame size
        if args.save and writer is None:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            h, w = annotated_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.save, fourcc, 20.0, (w, h))

        if writer is not None:
            writer.write(annotated_frame)

        if not args.no_display:
            cv2.imshow("Object Detection & Tracking - press 'q' to quit", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] 'q' pressed. Exiting...")
                break

    if writer is not None:
        writer.release()
        print(f"[INFO] Output video saved to: {args.save}")

    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
