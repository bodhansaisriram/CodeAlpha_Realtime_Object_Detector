"""
main_custom_sort.py
====================
An alternative entry point that demonstrates the detection + tracking
pipeline built "from scratch" using:
    - OpenCV for video I/O
    - YOLOv8 (Ultralytics) purely as a detector (no built-in tracker)
    - The custom SORT implementation in utils/sort.py for tracking

Use main.py for the recommended, production-ready pipeline
(YOLOv8 + ByteTrack/BoT-SORT). Use this script if you specifically want to
see/inspect/extend a hand-written SORT tracker.
"""

import argparse
import time

import cv2
import numpy as np
from ultralytics import YOLO

from utils.sort import Sort


def parse_args():
    parser = argparse.ArgumentParser(
        description="Object detection + custom SORT tracking demo"
    )
    parser.add_argument("--source", type=str, default="0",
                         help="Webcam index (e.g. '0') or path to a video file.")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="YOLOv8 model weights file.")
    parser.add_argument("--conf", type=float, default=0.4,
                         help="Minimum detection confidence.")
    return parser.parse_args()


def resolve_source(source: str):
    return int(source) if source.isdigit() else source


def main():
    args = parse_args()
    source = resolve_source(args.source)

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)
    names = model.names

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[INFO] End of stream.")
            break

        # 1) DETECTION
        results = model.predict(frame, conf=args.conf, verbose=False)[0]
        detections = []
        det_classes = {}
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            detections.append([x1, y1, x2, y2, conf])
            det_classes[(round(x1), round(y1), round(x2), round(y2))] = names[cls_id]

        detections = np.array(detections) if detections else np.empty((0, 5))

        # 2) TRACKING
        tracked = tracker.update(detections)

        # 3) DRAW RESULTS
        for x1, y1, x2, y2, track_id in tracked:
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID {int(track_id)}"
            cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        cv2.imshow("Detection + Custom SORT - press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
