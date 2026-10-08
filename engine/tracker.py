"""Lightweight centroid and IoU-based multi-face tracker."""

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple
from engine.detector import FaceDetection


@dataclass
class TrackedFace:
    track_id: int
    detection: FaceDetection
    disappeared_frames: int = 0


def calculate_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou


class FaceTracker:
    def __init__(self, max_disappeared: int = 15, max_distance: float = 120.0):
        self.next_id = 1
        self.tracks: Dict[int, TrackedFace] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: List[FaceDetection]) -> List[TrackedFace]:
        if not detections:
            # Increment disappeared count
            to_delete = []
            for tid, tracked in self.tracks.items():
                tracked.disappeared_frames += 1
                if tracked.disappeared_frames > self.max_disappeared:
                    to_delete.append(tid)
            for tid in to_delete:
                del self.tracks[tid]
            return list(self.tracks.values())

        if not self.tracks:
            # Register all new detections
            for det in detections:
                self.tracks[self.next_id] = TrackedFace(track_id=self.next_id, detection=det)
                self.next_id += 1
            return list(self.tracks.values())

        # Match existing tracks with detections based on centroid distance and IoU
        track_ids = list(self.tracks.keys())
        det_indices = list(range(len(detections)))

        # Compute cost matrix (distance - iou bonus)
        cost_matrix = []
        for tid in track_ids:
            tb = self.tracks[tid].detection.bbox
            tc_x, tc_y = tb[0] + tb[2] / 2.0, tb[1] + tb[3] / 2.0
            row = []
            for det in detections:
                db = det.bbox
                dc_x, dc_y = db[0] + db[2] / 2.0, db[1] + db[3] / 2.0
                dist = math.hypot(tc_x - dc_x, tc_y - dc_y)
                iou = calculate_iou(tb, db)
                cost = dist - (iou * 80.0)
                row.append(cost)
            cost_matrix.append(row)

        used_tracks = set()
        used_dets = set()

        # Greedy assignment
        pairs = []
        for t_idx in range(len(track_ids)):
            for d_idx in range(len(det_indices)):
                pairs.append((cost_matrix[t_idx][d_idx], t_idx, d_idx))
        pairs.sort(key=lambda x: x[0])

        for cost, t_idx, d_idx in pairs:
            if t_idx in used_tracks or d_idx in used_dets:
                continue
            if cost > self.max_distance:
                continue

            tid = track_ids[t_idx]
            self.tracks[tid].detection = detections[d_idx]
            self.tracks[tid].disappeared_frames = 0
            used_tracks.add(t_idx)
            used_dets.add(d_idx)

        # Unmatched tracks
        for t_idx, tid in enumerate(track_ids):
            if t_idx not in used_tracks:
                self.tracks[tid].disappeared_frames += 1

        # Delete expired tracks
        to_delete = [
            tid for tid, trk in self.tracks.items()
            if trk.disappeared_frames > self.max_disappeared
        ]
        for tid in to_delete:
            del self.tracks[tid]

        # Register new detections
        for d_idx in det_indices:
            if d_idx not in used_dets:
                self.tracks[self.next_id] = TrackedFace(
                    track_id=self.next_id,
                    detection=detections[d_idx],
                )
                self.next_id += 1

        # Return active tracks sorted by ID
        active = [trk for trk in self.tracks.values() if trk.disappeared_frames == 0]
        return sorted(active, key=lambda x: x.track_id)
