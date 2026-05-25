from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import supervision as sv

from .detector import DetectionBatch


@dataclass
class TrackedDetections:
    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    class_name: List[str]
    tracker_id: np.ndarray
    centers: np.ndarray


class TrafficTracker:
    def __init__(
        self,
        line_y: Optional[float] = None,
        class_name_lookup: Optional[Dict[int, str]] = None,
    ) -> None:
        self.tracker = sv.ByteTrack()
        self.line_y = line_y
        self.class_name_lookup = class_name_lookup
        self.counts_in: Dict[str, int] = {}
        self.counts_out: Dict[str, int] = {}
        self.last_center_y: Dict[int, float] = {}

    def _class_name(self, class_id: int) -> str:
        if isinstance(self.class_name_lookup, dict):
            return self.class_name_lookup.get(int(class_id), str(class_id))
        if isinstance(self.class_name_lookup, list) and int(class_id) < len(self.class_name_lookup):
            return self.class_name_lookup[int(class_id)]
        return str(class_id)

    def update(self, detection_batch: DetectionBatch, frame_shape: Tuple[int, int, int]) -> Tuple[TrackedDetections, List[Dict[str, str]]]:
        if self.line_y is None:
            self.line_y = frame_shape[0] / 2.0

        detections = sv.Detections(
            xyxy=detection_batch.xyxy,
            confidence=detection_batch.confidence,
            class_id=detection_batch.class_id,
        )
        tracked = self.tracker.update_with_detections(detections)

        if len(tracked) == 0:
            empty = TrackedDetections(
                xyxy=np.empty((0, 4), dtype=float),
                confidence=np.empty((0,), dtype=float),
                class_id=np.empty((0,), dtype=int),
                class_name=[],
                tracker_id=np.empty((0,), dtype=int),
                centers=np.empty((0, 2), dtype=float),
            )
            return empty, []

        centers = tracked.get_anchors_coordinates(anchor=sv.Position.CENTER)
        class_names = [self._class_name(class_id) for class_id in tracked.class_id]

        crossings = self._update_counts(tracked.tracker_id, centers, class_names)

        return (
            TrackedDetections(
                xyxy=tracked.xyxy,
                confidence=tracked.confidence,
                class_id=tracked.class_id,
                class_name=class_names,
                tracker_id=tracked.tracker_id,
                centers=centers,
            ),
            crossings,
        )

    def _update_counts(
        self,
        tracker_ids: np.ndarray,
        centers: np.ndarray,
        class_names: List[str],
    ) -> List[Dict[str, str]]:
        crossings: List[Dict[str, str]] = []
        if self.line_y is None:
            return crossings

        for index, track_id in enumerate(tracker_ids):
            if track_id is None:
                continue
            track_id_int = int(track_id)
            center_y = float(centers[index][1])
            prev_y = self.last_center_y.get(track_id_int)

            direction = None
            if prev_y is not None:
                if prev_y < self.line_y <= center_y:
                    direction = "IN"
                elif prev_y > self.line_y >= center_y:
                    direction = "OUT"

            self.last_center_y[track_id_int] = center_y

            if direction:
                class_name = class_names[index]
                if direction == "IN":
                    self.counts_in[class_name] = self.counts_in.get(class_name, 0) + 1
                else:
                    self.counts_out[class_name] = self.counts_out.get(class_name, 0) + 1

                crossings.append(
                    {
                        "track_id": str(track_id_int),
                        "class_name": class_name,
                        "direction": direction,
                    }
                )

        return crossings
