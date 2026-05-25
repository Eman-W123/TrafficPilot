import csv
import json
import os
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .detector import TrafficDetector
from .tracker import TrafficTracker


class TrafficAgent:
    def __init__(
        self,
        detector: TrafficDetector,
        tracker: TrafficTracker,
        output_dir: str = "outputs",
        log_path: Optional[str] = None,
        history_size: int = 30,
        congestion_threshold: int = 15,
        congestion_frames: int = 5,
        stop_frames: int = 10,
        stop_movement_px: float = 2.0,
        frame_stride: int = 1,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.output_dir = output_dir
        self.history = deque(maxlen=history_size)
        self.congestion_threshold = congestion_threshold
        self.congestion_frames = congestion_frames
        self.stop_frames = stop_frames
        self.stop_movement_px = stop_movement_px
        self.frame_stride = max(1, frame_stride)

        self.congestion_streak = 0
        self.track_state: Dict[int, Dict[str, object]] = {}

        self.log_path = log_path or os.path.join(self.output_dir, "logs", "events.csv")
        self._ensure_directories()
        self._init_log()

        self.metrics: Dict[str, object] = {
            "frame_ids": [],
            "total_counts": [],
            "class_counts": [],
            "confidence_scores": [],
            "centers": [],
            "alerts": [],
            "in_counts": {},
            "out_counts": {},
            "frame_shape": None,
        }

        self._palette = [
            (0, 204, 255),
            (255, 153, 51),
            (0, 153, 0),
            (204, 0, 204),
            (51, 102, 255),
            (255, 102, 102),
        ]

    def _ensure_directories(self) -> None:
        os.makedirs(os.path.join(self.output_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "reports"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "annotated_frames"), exist_ok=True)

    def _init_log(self) -> None:
        if os.path.exists(self.log_path):
            return
        with open(self.log_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp", "frame_id", "event_type", "severity", "details"])

    def log_event(self, event_type: str, frame_id: int, severity: str, details: Dict[str, object]) -> None:
        timestamp = datetime.utcnow().isoformat()
        with open(self.log_path, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([timestamp, frame_id, event_type, severity, json.dumps(details)])

    def perceive(self, frame: np.ndarray, frame_id: int, timestamp: float) -> Dict[str, object]:
        detection_batch = self.detector.detect(frame)
        tracked, crossings = self.tracker.update(detection_batch, frame.shape)

        vehicles: List[Dict[str, object]] = []
        for idx, track_id in enumerate(tracked.tracker_id):
            vehicles.append(
                {
                    "id": int(track_id) if track_id is not None else -1,
                    "class_id": int(tracked.class_id[idx]),
                    "class_name": tracked.class_name[idx],
                    "confidence": float(tracked.confidence[idx]),
                    "bbox": tracked.xyxy[idx].tolist(),
                    "center": tracked.centers[idx].tolist(),
                }
            )

        observation = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "vehicles": vehicles,
            "crossings": crossings,
        }
        return observation

    def reason(self, observation: Dict[str, object]) -> Dict[str, object]:
        vehicles = observation["vehicles"]
        total_count = len(vehicles)
        class_counts: Dict[str, int] = {}

        for vehicle in vehicles:
            class_name = vehicle["class_name"]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        dominant_class = None
        if class_counts:
            dominant_class = max(class_counts, key=class_counts.get)

        alerts: List[Dict[str, object]] = []

        if total_count > self.congestion_threshold:
            self.congestion_streak += 1
        else:
            self.congestion_streak = 0

        if self.congestion_streak >= self.congestion_frames:
            alerts.append(
                {
                    "type": "CONGESTION",
                    "severity": "high",
                    "message": "Sustained vehicle count above threshold",
                }
            )

        for vehicle in vehicles:
            track_id = vehicle["id"]
            if track_id < 0:
                continue
            center = np.array(vehicle["center"], dtype=float)
            state = self.track_state.get(track_id, {"center": center, "stationary": 0, "alerted": False})
            prev_center = np.array(state["center"], dtype=float)
            movement = float(np.linalg.norm(center - prev_center))

            if movement < self.stop_movement_px:
                state["stationary"] = int(state["stationary"]) + 1
            else:
                state["stationary"] = 0

            if state["stationary"] >= self.stop_frames and not state["alerted"]:
                alerts.append(
                    {
                        "type": "SUDDEN_STOP",
                        "severity": "medium",
                        "message": f"Vehicle {track_id} stationary",
                        "track_id": track_id,
                        "class_name": vehicle["class_name"],
                    }
                )
                state["alerted"] = True

            state["center"] = center
            self.track_state[track_id] = state

        decision = {
            "total_count": total_count,
            "class_counts": class_counts,
            "dominant_class": dominant_class,
            "alerts": alerts,
        }
        return decision

    def trigger_alert(self, alert: Dict[str, object], frame_id: int) -> None:
        self.log_event(
            event_type=f"ALERT_{alert['type']}",
            frame_id=frame_id,
            severity=str(alert.get("severity", "medium")),
            details=alert,
        )
        print(f"[{frame_id}] ALERT {alert['type']}: {alert.get('message', '')}")

    def annotate_frame(
        self,
        frame: np.ndarray,
        vehicles: List[Dict[str, object]],
        alerts: List[Dict[str, object]],
    ) -> np.ndarray:
        for vehicle in vehicles:
            bbox = vehicle["bbox"]
            class_name = vehicle["class_name"]
            track_id = vehicle["id"]
            color = self._color_for(class_name)

            x1, y1, x2, y2 = [int(value) for value in bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} #{track_id}"
            cv2.putText(frame, label, (x1, max(y1 - 8, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if alerts:
            banner_height = 30
            cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_height), (0, 0, 0), -1)
            alert_text = " | ".join([alert["type"] for alert in alerts])
            cv2.putText(frame, alert_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        return frame

    def _color_for(self, key: str) -> Tuple[int, int, int]:
        index = sum(ord(char) for char in key) % len(self._palette)
        return self._palette[index]

    def _collect_metrics(
        self,
        frame_id: int,
        frame: np.ndarray,
        observation: Dict[str, object],
        decision: Dict[str, object],
    ) -> None:
        self.metrics["frame_ids"].append(frame_id)
        self.metrics["total_counts"].append(decision["total_count"])
        self.metrics["class_counts"].append(decision["class_counts"])

        for vehicle in observation["vehicles"]:
            self.metrics["confidence_scores"].append(vehicle["confidence"])
            self.metrics["centers"].append(vehicle["center"])

        for alert in decision["alerts"]:
            self.metrics["alerts"].append({"frame_id": frame_id, **alert})

        if self.metrics["frame_shape"] is None:
            self.metrics["frame_shape"] = frame.shape

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp: float,
        log_events: bool = True,
    ) -> Dict[str, object]:
        observation = self.perceive(frame, frame_id, timestamp)
        decision = self.reason(observation)

        if log_events:
            for crossing in observation["crossings"]:
                event_type = f"COUNT_{crossing['direction']}"
                self.log_event(
                    event_type=event_type,
                    frame_id=frame_id,
                    severity="info",
                    details=crossing,
                )

            for alert in decision["alerts"]:
                self.trigger_alert(alert, frame_id)

        annotated = self.annotate_frame(frame.copy(), observation["vehicles"], decision["alerts"])
        self._collect_metrics(frame_id, frame, observation, decision)

        return {
            "observation": observation,
            "decision": decision,
            "annotated": annotated,
        }

    def run(
        self,
        video_path: str,
        output_video_path: Optional[str] = None,
        save_frames: bool = False,
        max_frames: Optional[int] = None,
    ) -> Dict[str, object]:
        if output_video_path is None:
            output_video_path = os.path.join(self.output_dir, "annotated_video.mp4")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        frame_id = 0
        progress = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), desc="Processing frames")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % self.frame_stride != 0:
                frame_id += 1
                progress.update(1)
                continue

            timestamp = frame_id / fps
            result = self.process_frame(frame, frame_id, timestamp, log_events=True)
            annotated = result["annotated"]
            writer.write(annotated)

            if save_frames:
                frame_path = os.path.join(self.output_dir, "annotated_frames", f"frame_{frame_id:06d}.jpg")
                cv2.imwrite(frame_path, annotated)

            frame_id += 1
            progress.update(1)

            if max_frames is not None and frame_id >= max_frames:
                break

        progress.close()
        cap.release()
        writer.release()

        self.metrics["in_counts"] = dict(self.tracker.counts_in)
        self.metrics["out_counts"] = dict(self.tracker.counts_out)

        return self.metrics
