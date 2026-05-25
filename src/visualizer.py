import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Visualizer:
    def __init__(self, output_dir: str = "outputs/reports") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid")

    def generate_all(self, metrics: Dict[str, object]) -> Dict[str, str]:
        paths = {
            "vehicle_count": self.plot_vehicle_count_over_time(metrics),
            "class_distribution": self.plot_class_distribution(metrics),
            "congestion_heatmap": self.plot_congestion_heatmap(metrics),
            "alert_timeline": self.plot_alert_timeline(metrics),
            "confidence_hist": self.plot_confidence_histogram(metrics),
            "in_out": self.plot_in_out(metrics),
        }
        return paths

    def plot_vehicle_count_over_time(self, metrics: Dict[str, object]) -> str:
        frame_ids = metrics.get("frame_ids", [])
        class_counts = metrics.get("class_counts", [])
        df = pd.DataFrame(class_counts).fillna(0)
        df["frame_id"] = frame_ids

        plt.figure(figsize=(10, 5))
        for column in df.columns:
            if column == "frame_id":
                continue
            plt.plot(df["frame_id"], df[column], label=column)
        plt.title("Vehicle Count Over Time")
        plt.xlabel("Frame")
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()

        path = os.path.join(self.output_dir, "vehicle_count_over_time.png")
        plt.savefig(path)
        plt.close()
        return path

    def plot_class_distribution(self, metrics: Dict[str, object]) -> str:
        in_counts = metrics.get("in_counts", {})
        out_counts = metrics.get("out_counts", {})
        totals: Dict[str, int] = {}
        for key in set(in_counts) | set(out_counts):
            totals[key] = int(in_counts.get(key, 0)) + int(out_counts.get(key, 0))

        labels = list(totals.keys())
        values = list(totals.values())

        plt.figure(figsize=(6, 6))
        if values:
            plt.pie(values, labels=labels, autopct="%1.1f%%")
        else:
            plt.text(0.5, 0.5, "No data", ha="center", va="center")
        plt.title("Vehicle Class Distribution")
        plt.tight_layout()

        path = os.path.join(self.output_dir, "vehicle_class_distribution.png")
        plt.savefig(path)
        plt.close()
        return path

    def plot_congestion_heatmap(self, metrics: Dict[str, object]) -> str:
        centers = np.array(metrics.get("centers", []), dtype=float)
        frame_shape = metrics.get("frame_shape")

        plt.figure(figsize=(7, 5))
        if centers.size > 0:
            x = centers[:, 0]
            y = centers[:, 1]
            plt.hexbin(x, y, gridsize=40, cmap="inferno")
            plt.gca().invert_yaxis()
        else:
            plt.text(0.5, 0.5, "No data", ha="center", va="center")
        if frame_shape is not None:
            plt.xlim(0, frame_shape[1])
            plt.ylim(frame_shape[0], 0)
        plt.title("Congestion Heatmap")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.tight_layout()

        path = os.path.join(self.output_dir, "congestion_heatmap.png")
        plt.savefig(path)
        plt.close()
        return path

    def plot_alert_timeline(self, metrics: Dict[str, object]) -> str:
        alerts = metrics.get("alerts", [])
        plt.figure(figsize=(10, 3))

        if alerts:
            df = pd.DataFrame(alerts)
            alert_types = sorted(df["type"].unique())
            type_to_y = {alert_type: index + 1 for index, alert_type in enumerate(alert_types)}

            for alert_type, group in df.groupby("type"):
                y = type_to_y[alert_type]
                plt.vlines(group["frame_id"], y - 0.4, y + 0.4, label=alert_type)

            plt.yticks(list(type_to_y.values()), list(type_to_y.keys()))
            plt.legend(loc="upper right")
        else:
            plt.text(0.5, 0.5, "No alerts", ha="center", va="center")

        plt.title("Alert Timeline")
        plt.xlabel("Frame")
        plt.ylabel("Alert Type")
        plt.tight_layout()

        path = os.path.join(self.output_dir, "alert_timeline.png")
        plt.savefig(path)
        plt.close()
        return path

    def plot_confidence_histogram(self, metrics: Dict[str, object]) -> str:
        confidences = metrics.get("confidence_scores", [])
        plt.figure(figsize=(7, 4))
        if confidences:
            plt.hist(confidences, bins=20, color="#4c72b0", alpha=0.8)
        else:
            plt.text(0.5, 0.5, "No data", ha="center", va="center")
        plt.title("Confidence Score Distribution")
        plt.xlabel("Confidence")
        plt.ylabel("Frequency")
        plt.tight_layout()

        path = os.path.join(self.output_dir, "confidence_histogram.png")
        plt.savefig(path)
        plt.close()
        return path

    def plot_in_out(self, metrics: Dict[str, object]) -> str:
        in_counts = metrics.get("in_counts", {})
        out_counts = metrics.get("out_counts", {})
        classes = sorted(set(in_counts) | set(out_counts))

        in_values = [int(in_counts.get(cls, 0)) for cls in classes]
        out_values = [int(out_counts.get(cls, 0)) for cls in classes]

        x = np.arange(len(classes))
        width = 0.35

        plt.figure(figsize=(8, 4))
        if classes:
            plt.bar(x - width / 2, in_values, width, label="IN")
            plt.bar(x + width / 2, out_values, width, label="OUT")
            plt.xticks(x, classes, rotation=30, ha="right")
            plt.legend()
        else:
            plt.text(0.5, 0.5, "No data", ha="center", va="center")
        plt.title("IN vs OUT Traffic")
        plt.xlabel("Class")
        plt.ylabel("Count")
        plt.tight_layout()

        path = os.path.join(self.output_dir, "in_out_traffic.png")
        plt.savefig(path)
        plt.close()
        return path
