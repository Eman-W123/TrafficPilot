import csv
import os
from typing import Dict, List, Optional

import numpy as np


class ReportGenerator:
    def __init__(self, log_path: str = "outputs/logs/events.csv") -> None:
        self.log_path = log_path

    def _read_events(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.log_path):
            return []
        with open(self.log_path, "r", newline="") as file:
            reader = csv.DictReader(file)
            return list(reader)

    def summarize(self, metrics: Dict[str, object]) -> Dict[str, object]:
        in_counts = metrics.get("in_counts", {})
        out_counts = metrics.get("out_counts", {})
        totals = {key: int(in_counts.get(key, 0)) + int(out_counts.get(key, 0)) for key in set(in_counts) | set(out_counts)}

        alerts = metrics.get("alerts", [])
        alert_counts: Dict[str, int] = {}
        for alert in alerts:
            alert_type = alert.get("type", "UNKNOWN")
            alert_counts[alert_type] = alert_counts.get(alert_type, 0) + 1

        total_counts = metrics.get("total_counts", [])
        frame_ids = metrics.get("frame_ids", [])
        peak_frame = None
        if total_counts and frame_ids:
            peak_index = int(np.argmax(total_counts))
            peak_frame = frame_ids[peak_index]

        confidences = metrics.get("confidence_scores", [])
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        summary = {
            "totals_by_class": totals,
            "alert_counts": alert_counts,
            "total_alerts": sum(alert_counts.values()),
            "peak_congestion_frame": peak_frame,
            "avg_confidence": avg_conf,
        }
        return summary

    def render_markdown(self, summary: Dict[str, object]) -> str:
        totals = summary.get("totals_by_class", {})
        alert_counts = summary.get("alert_counts", {})
        peak_frame = summary.get("peak_congestion_frame")
        avg_conf = summary.get("avg_confidence", 0.0)

        totals_lines = "\n".join([f"- {key}: {value}" for key, value in totals.items()]) or "- No counts recorded"
        alert_lines = "\n".join([f"- {key}: {value}" for key, value in alert_counts.items()]) or "- No alerts"

        report = f"""# Technical Report

## Abstract
This project implements a traffic monitoring agent that combines YOLOv8 detection, ByteTrack tracking, and a Perceive-Reason-Act loop to identify vehicles, count flow across a virtual line, and trigger congestion and stop alerts.

## Introduction
Autonomous monitoring of traffic reduces manual oversight by converting video streams into structured events. The system focuses on real-time detection, tracking stability, and interpretable alerts.

## Dataset Description
The pipeline can process a single MP4 video input or the optional UA-DETRAC dataset. Frames are sampled directly from the video and passed to the detector without custom training.

## Methodology
- YOLOv8m provides object detection for vehicle classes.
- ByteTrack associates detections into tracks with persistent IDs.
- The agent performs Perceive-Reason-Act processing on each frame.

## Feature Engineering
Key features include frame-level vehicle counts, class distributions, per-track motion, and flow across the counting line.

## Visualizations
Include the six generated plots: counts over time, class distribution, congestion heatmap, alert timeline, confidence histogram, and IN vs OUT counts.

## Results and Analysis
- Average confidence: {avg_conf:.3f}
- Peak congestion frame: {peak_frame}
- Vehicle counts by class:\n{totals_lines}
- Alert counts:\n{alert_lines}

## Agentic AI Discussion
The agent transforms raw detections into actionable decisions through a structured reasoning layer, allowing it to autonomously log events and flag anomalies.

## Conclusion and Future Work
Future enhancements include adaptive thresholds, multi-camera fusion, and deployment with GPU acceleration.

## References
- YOLOv8 documentation
- ByteTrack paper
- UA-DETRAC dataset
"""
        return report
