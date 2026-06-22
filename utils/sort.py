"""
sort.py - A minimal, dependency-light implementation of SORT
(Simple Online and Realtime Tracking).

This module is provided as a reference/educational implementation so the
project demonstrates understanding of the underlying tracking algorithm,
in addition to using Ultralytics' built-in ByteTrack/BoT-SORT (used in
main.py for production-quality real-time performance).

It uses:
    - A Kalman filter to predict each tracked object's next position.
    - The Hungarian algorithm (via scipy) to associate new detections
      with existing tracks based on IoU (Intersection over Union).

Usage:
    from utils.sort import Sort
    tracker = Sort()
    # detections: Nx5 numpy array of [x1, y1, x2, y2, confidence]
    tracked_objects = tracker.update(detections)
    # tracked_objects: Nx5 numpy array of [x1, y1, x2, y2, track_id]
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    """Compute IoU between two sets of bounding boxes."""
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - intersection
    return intersection / np.maximum(union, 1e-6)


def bbox_to_state(bbox):
    """Convert [x1,y1,x2,y2] -> [cx, cy, s, r] (center, scale, aspect ratio)."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / max(h, 1e-6)
    return np.array([cx, cy, s, r]).reshape((4, 1))


def state_to_bbox(state):
    """Convert [cx, cy, s, r] -> [x1, y1, x2, y2]."""
    cx, cy, s, r = state[0], state[1], state[2], state[3]
    w = np.sqrt(max(s * r, 0))
    h = s / max(w, 1e-6)
    return np.array(
        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0]
    ).reshape((1, 4))


class KalmanBoxTracker:
    """Tracks a single object's bounding box using a simple constant-velocity
    Kalman filter on [cx, cy, s, r, vcx, vcy, vs]."""

    count = 0

    def __init__(self, bbox):
        self.ndim = 7
        self.x = np.zeros((self.ndim, 1))
        self.x[:4] = bbox_to_state(bbox)

        self.F = np.eye(self.ndim)
        for i in range(3):
            self.F[i, i + 4] = 1.0  # constant velocity model

        self.H = np.zeros((4, self.ndim))
        self.H[:4, :4] = np.eye(4)

        self.P = np.eye(self.ndim) * 10.0
        self.Q = np.eye(self.ndim) * 0.01
        self.R = np.eye(4) * 1.0

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.time_since_update = 0
        self.hits = 0
        self.age = 0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hits = 0
        self.time_since_update += 1
        return state_to_bbox(self.x.flatten())

    def update(self, bbox):
        z = bbox_to_state(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.ndim) - K @ self.H) @ self.P
        self.time_since_update = 0
        self.hits += 1

    def get_state(self):
        return state_to_bbox(self.x.flatten())


class Sort:
    """SORT multi-object tracker."""

    def __init__(self, max_age=5, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, detections):
        """
        detections: Nx5 array [x1, y1, x2, y2, score]
        returns: Mx5 array [x1, y1, x2, y2, track_id]
        """
        self.frame_count += 1

        predicted_boxes = []
        for t in self.trackers:
            predicted_boxes.append(t.predict().flatten())
        predicted_boxes = (
            np.array(predicted_boxes) if predicted_boxes else np.empty((0, 4))
        )

        matched, unmatched_dets, unmatched_trks = self._associate(
            detections[:, :4] if len(detections) else np.empty((0, 4)),
            predicted_boxes,
        )

        for d_idx, t_idx in matched:
            self.trackers[t_idx].update(detections[d_idx, :4])

        for d_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[d_idx, :4]))

        results = []
        alive_trackers = []
        for t in self.trackers:
            if t.time_since_update < self.max_age:
                alive_trackers.append(t)
                if t.hits >= self.min_hits or self.frame_count <= self.min_hits:
                    bbox = t.get_state().flatten()
                    results.append([*bbox, t.id])
        self.trackers = alive_trackers

        return np.array(results) if results else np.empty((0, 5))

    def _associate(self, detections, predicted_boxes):
        if len(predicted_boxes) == 0 or len(detections) == 0:
            return [], list(range(len(detections))), list(range(len(predicted_boxes)))

        iou_matrix = iou_batch(detections, predicted_boxes)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched, unmatched_dets, unmatched_trks = [], [], []
        for d in range(len(detections)):
            if d not in row_ind:
                unmatched_dets.append(d)
        for t in range(len(predicted_boxes)):
            if t not in col_ind:
                unmatched_trks.append(t)

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < self.iou_threshold:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
            else:
                matched.append((r, c))

        return matched, unmatched_dets, unmatched_trks
