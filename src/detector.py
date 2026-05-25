from dataclasses import dataclass
from typing import List

import numpy as np
from ultralytics import YOLO

VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}


@dataclass
class DetectionBatch:
    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    class_name: List[str]


class TrafficDetector:
    def __init__(self, model_path: str = "yolov8m.pt", device: str = "cpu", conf: float = 0.25) -> None:
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf
        self.class_names = self.model.names

    def _class_name(self, class_id: int) -> str:
        if isinstance(self.class_names, dict):
            return self.class_names.get(int(class_id), str(class_id))
        if isinstance(self.class_names, list) and int(class_id) < len(self.class_names):
            return self.class_names[int(class_id)]
        return str(class_id)

    def detect(self, frame: np.ndarray) -> DetectionBatch:
        results = self.model.predict(frame, device=self.device, conf=self.conf, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return DetectionBatch(
                xyxy=np.empty((0, 4), dtype=float),
                confidence=np.empty((0,), dtype=float),
                class_id=np.empty((0,), dtype=int),
                class_name=[],
            )

        boxes = results[0].boxes
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()

        keep = np.isin(class_ids, list(VEHICLE_CLASS_IDS))
        xyxy = xyxy[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]

        class_names = [self._class_name(class_id) for class_id in class_ids]

        return DetectionBatch(
            xyxy=xyxy,
            confidence=confidences,
            class_id=class_ids,
            class_name=class_names,
        )
