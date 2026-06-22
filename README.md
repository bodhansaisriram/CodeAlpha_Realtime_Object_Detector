# Real-Time Object Detection and Tracking

A real-time computer vision pipeline that detects objects in a webcam feed or
video file using **YOLOv8**, and tracks each object across frames using a
**SORT-family tracking algorithm** (ByteTrack / BoT-SORT), assigning every
object a persistent ID and drawing labeled bounding boxes live on screen.

This project covers:
real-time video input, pre-trained object detection models, frame-by-frame
processing, multi-object tracking, and live annotated visualization.

---

## Demo (what you'll see)

A live window showing the video feed with, for every detected object:
- A bounding box
- The predicted class label (e.g. `person`, `car`, `dog`)
- The detection confidence score
- A unique, persistent **tracking ID** (e.g. `ID 4`) that stays the same
  for that object as long as it remains in frame
- A live FPS counter

---

## How it works

```
 ┌──────────────┐    ┌───────────────────┐    ┌────────────────────┐    ┌──────────────────┐
 │  Video Input  │ →  │  YOLOv8 Detector  │ →  │  Tracker (SORT /   │ →  │  Annotated Output │
 │ (webcam/file) │    │  (pre-trained)    │    │  ByteTrack/BoT-SORT│    │  (boxes+ID+label) │
 └──────────────┘    └───────────────────┘    └────────────────────┘    └──────────────────┘
```

1. **Video input** — `cv2.VideoCapture` (handled internally by Ultralytics in
   `main.py`, or explicitly in `main_custom_sort.py`) reads frames from a
   webcam, a local video file, or a stream URL, one frame at a time.
2. **Detection** — Each frame is passed through **YOLOv8**
   (`yolov8n.pt`, pre-trained on the 80-class COCO dataset), which returns
   bounding boxes, class IDs, and confidence scores for all detected objects.
3. **Tracking** — Detections are handed to a SORT-family tracker:
   - A **Kalman filter** predicts where each previously-tracked object should
     be in the current frame, based on its motion in past frames.
   - The **Hungarian algorithm** matches new detections to existing tracks
     using IoU (Intersection-over-Union) overlap.
   - Matched tracks are updated, unmatched detections start new tracks, and
     tracks that go unmatched for too long are deleted.
   - This is exactly how the classic **SORT** algorithm works — `main.py`
     uses Ultralytics' built-in **ByteTrack**/**BoT-SORT** (modern,
     production-grade SORT-family trackers), and `main_custom_sort.py` uses
     a hand-written SORT implementation (`utils/sort.py`) included in this
     repo for transparency/learning purposes.
4. **Visualization** — Boxes, labels, confidence, and track IDs are drawn on
   the frame in real time with OpenCV and displayed in a live window
   (and optionally saved to a video file).

---

## Project structure

```
object-detection-tracking/
├── main.py                 # Recommended: YOLOv8 + ByteTrack/BoT-SORT (fast, robust)
├── main_custom_sort.py      # Alternative: YOLOv8 + custom hand-written SORT tracker
├── utils/
│   ├── __init__.py
│   └── sort.py              # Custom SORT implementation (Kalman filter + Hungarian algorithm)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Requirements

- Python 3.9+
- A webcam (optional — you can use a video file instead)
- ~200MB free disk space (for the pre-trained model weights, downloaded
  automatically on first run)

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/object-detection-tracking.git
cd object-detection-tracking

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

The first time you run the project, Ultralytics will automatically download
the pre-trained `yolov8n.pt` weights file (~6 MB) from its model hub — no
manual download needed.

---

## How to run

### Option A — Recommended pipeline (YOLOv8 + ByteTrack/BoT-SORT)

**Using your webcam:**
```bash
python main.py --source 0
```

**Using a video file:**
```bash
python main.py --source path/to/video.mp4
```

**Save the annotated output to a file:**
```bash
python main.py --source 0 --save output/result.mp4
```

**Detect only specific classes** (e.g. only people and cars — COCO class IDs
`0` = person, `2` = car):
```bash
python main.py --source 0 --classes 0 2
```

**Use a more accurate (but slower) model:**
```bash
python main.py --source 0 --model yolov8s.pt
```

**Switch tracker to BoT-SORT** (adds appearance re-identification, more
robust to occlusion, slightly slower):
```bash
python main.py --source 0 --tracker botsort.yaml
```

Press **`q`** in the video window at any time to quit.

#### All command-line options

| Flag           | Default          | Description                                              |
|-----------------|------------------|-----------------------------------------------------------|
| `--source`      | `0`              | Webcam index, video file path, or stream URL              |
| `--model`       | `yolov8n.pt`     | YOLOv8 weights file (`yolov8n/s/m/l/x.pt`)                 |
| `--tracker`     | `bytetrack.yaml` | `bytetrack.yaml` or `botsort.yaml`                         |
| `--conf`        | `0.4`            | Minimum detection confidence (0–1)                         |
| `--classes`     | all              | Restrict to specific COCO class IDs                        |
| `--device`      | `cpu`            | `cpu`, `0` (GPU), `mps`, etc.                               |
| `--save`        | None             | Path to save annotated output video                        |
| `--no-display`  | off              | Disable the live display window (headless mode)            |

### Option B — Custom from-scratch SORT tracker

If you'd like to see the tracking math (Kalman filter + Hungarian algorithm)
running explicitly instead of through Ultralytics' built-in tracker:

```bash
python main_custom_sort.py --source 0
```

---

## Notes on performance

- `yolov8n.pt` ("nano") is used by default because it runs in real time even
  on a CPU. For higher accuracy at the cost of speed, switch to
  `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, or `yolov8x.pt`.
- If you have an NVIDIA GPU with CUDA installed, pass `--device 0` for a
  large speed boost.
- Lowering `--conf` detects more (but noisier) objects; raising it gives
  fewer, more confident detections.

## Troubleshooting

- **Webcam doesn't open**: try `--source 1` or `--source 2` (some systems
  have multiple camera indices), and make sure no other app is using the
  camera.
- **Model download fails**: check your internet connection — the weights are
  fetched from Ultralytics' servers on first run only.
- **Window doesn't appear / running on a server**: use `--no-display`
  together with `--save output/result.mp4` to process without a GUI.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
