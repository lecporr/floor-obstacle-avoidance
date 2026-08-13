"""
Live webcam demo: point your laptop camera at the floor or objects and watch the
avoidance command update in real time.

    python src/infer/live_demo.py --weights yolov8n.pt
    python src/infer/live_demo.py --source demo.mp4 --record out.mp4

Press q to quit.
"""
from __future__ import annotations
import argparse, os, sys, time
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infer.detector import ObstacleDetector
from infer.visualize import draw
from avoidance.controller import AvoidanceController, RobotParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--source", default="0", help="camera index or video path")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--record", default=None, help="optional output .mp4")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"could not open source: {args.source}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    det = ObstacleDetector(args.weights, conf=args.conf)
    ctrl = AvoidanceController(w, h, RobotParams())
    writer = None
    if args.record:
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                 20, (w, h))

    fps, last = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections = det.detect(frame)
        cmd = ctrl.step(detections)
        frame = draw(frame, detections, cmd)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-3, now - last))
        last = now
        cv2.putText(frame, f"{fps:4.1f} FPS", (frame.shape[1] - 90, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if writer:
            writer.write(frame)
        cv2.imshow("Floor obstacle avoidance (perception -> control)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
