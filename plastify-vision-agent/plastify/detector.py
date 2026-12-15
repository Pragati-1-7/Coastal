"""YOLO detector wrapper (team-trained best.pt: Glass, Metal, Plastic, Trash)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np


class TrashDetector:
    def __init__(self, weights: Path, conf: float = 0.25, imgsz: int = 960):
        from ultralytics import YOLO  # heavy import, keep lazy

        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz
        self.names = self.model.names

    def detect(self, frame: np.ndarray) -> dict:
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        dets = []
        for box, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = map(int, box)
            mask[y1:y2, x1:x2] = 1  # union, so overlapping boxes are not double counted
            dets.append({"cls": self.names[int(cls)], "conf": round(float(conf), 3),
                         "box": [x1, y1, x2, y2]})
        counts = Counter(d["cls"] for d in dets)
        return {
            "count": len(dets),
            "by_class": dict(counts),
            "coverage": round(float(mask.mean()), 4),
            "mean_conf": round(float(np.mean([d["conf"] for d in dets])), 3) if dets else 0.0,
            "detections": dets,
            "annotated": r.plot(line_width=max(2, w // 800)),
        }


def annotate_status(img: np.ndarray, text: str, color=(0, 0, 255)) -> np.ndarray:
    out = img.copy()
    scale = max(0.8, out.shape[1] / 1600)
    cv2.rectangle(out, (0, 0), (out.shape[1], int(50 * scale)), (0, 0, 0), -1)
    cv2.putText(out, text, (10, int(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)
    return out
