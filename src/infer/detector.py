"""
Thin wrapper around an Ultralytics YOLO model that emits the Detection objects
the avoidance controller consumes.

Works with either:
  * the stock COCO `yolov8n.pt` (so the live demo runs the moment you clone),
  * or your fine-tuned floor-obstacle weights (pass --weights runs/.../best.pt).

The COCO->obstacle map lets the base model already surface the pet-relevant
classes (dog, cat, bowl, ball, teddy bear) as avoidance targets, which is enough
to demo end-to-end before you fine-tune on the custom classes.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from avoidance.controller import Detection

# COCO class name -> our obstacle taxonomy. Anything unmapped is ignored.
COCO_TO_OBSTACLE = {
    "dog": "pet", "cat": "pet",
    "bowl": "pet_bowl",
    "sports ball": "toy", "teddy bear": "toy", "frisbee": "toy",
    "bottle": "toy", "cup": "toy",
    "backpack": "shoe", "handbag": "shoe", "suitcase": "shoe",  # low soft obstacles
    "book": "sock", "cell phone": "cord", "remote": "cord",     # small/thin -> hazard-like
}


class ObstacleDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35,
                 class_map: dict = None, imgsz: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        # If the weights are already our custom classes, map identity.
        names = set(self.model.names.values())
        if class_map is not None:
            self.class_map = class_map
        elif names & set(COCO_TO_OBSTACLE.keys()):
            self.class_map = COCO_TO_OBSTACLE
        else:
            self.class_map = {n: n for n in names}  # custom weights: identity

    def detect(self, frame) -> list[Detection]:
        """frame: BGR numpy array (OpenCV). Returns mapped Detections."""
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                 verbose=False)[0]
        out = []
        for b in res.boxes:
            raw = self.model.names[int(b.cls)]
            mapped = self.class_map.get(raw)
            if mapped is None:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Detection(mapped, float(b.conf), x1, y1, x2, y2))
        return out
