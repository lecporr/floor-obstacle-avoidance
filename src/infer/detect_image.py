"""
Run the full perception -> avoidance pipeline on a single image and save an
annotated result. Use a photo of a cluttered floor to inspect the command the
robot would issue.

    python src/infer/detect_image.py --image path.jpg --weights yolov8n.pt
"""
from __future__ import annotations
import argparse, os, sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infer.detector import ObstacleDetector
from infer.visualize import draw
from avoidance.controller import AvoidanceController, RobotParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="assets/demo_output.jpg")
    args = ap.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"could not read image: {args.image}")
    h, w = frame.shape[:2]

    det = ObstacleDetector(args.weights, conf=args.conf)
    ctrl = AvoidanceController(w, h, RobotParams())

    detections = det.detect(frame)
    cmd = ctrl.step(detections)
    out = draw(frame, detections, cmd)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"detections: {[(d.cls_name, round(d.confidence,2)) for d in detections]}")
    print(f"command   : {cmd.action.value}  v={cmd.linear:+.2f} w={cmd.angular:+.2f}")
    print(f"reason    : {cmd.reason}")
    print(f"frame     : {cmd.to_frame().hex()}  (10-byte MCU control packet)")
    print(f"saved     : {args.out}")


if __name__ == "__main__":
    main()
