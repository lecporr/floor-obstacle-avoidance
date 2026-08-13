"""
Thin-client dashboard server for the obstacle-avoidance demo.

Runs the perception -> avoidance pipeline in a background thread and serves:
  GET /            the dashboard (src/app/dashboard.html)
  GET /video       MJPEG stream of the annotated camera frame (light overlay)
  GET /telemetry   Server-Sent Events: JSON per frame (action, wheels, clearance, ...)

Three modes, chosen by flags (the launchers pick for you):
  live   (default) : webcam index 0
  video  --source X.mp4
  demo   --demo    : synthetic animated scene -- NO camera or model required.
                     If the webcam cannot open in live mode, the server falls back
                     to the demo so the dashboard remains active.

    python src/app/server.py                 # live camera (falls back to demo)
    python src/app/server.py --demo          # guaranteed synthetic demo
    python src/app/server.py --source clip.mp4
"""
from __future__ import annotations
import argparse, os, sys, threading, time, json, math

import cv2
import numpy as np
from flask import Flask, Response, send_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                      # src/
from avoidance.controller import (                              # noqa: E402
    AvoidanceController, RobotParams, Detection, Action)

W, H = 640, 480
ACTION_RGB = {
    "CRUISE": "#3fb950", "STEER_LEFT": "#4c9be8", "STEER_RIGHT": "#4c9be8",
    "STOP": "#f2545b", "REVERSE": "#f2545b",
}
BOX_BGR = {
    "cord": (60, 60, 240), "small_toy": (60, 60, 240), "pet_waste": (60, 60, 240),
    "shoe": (60, 170, 250), "sock": (60, 170, 250), "pet_bowl": (60, 170, 250),
    "toy": (60, 170, 250), "pet": (80, 220, 240),
}

state = {"jpeg": None, "tel": {}, "lock": threading.Lock()}


# ---------- light overlay (boxes + corridors only; readouts live in HTML) ----------
def draw_light(frame, dets, nearfield_frac):
    h, w = frame.shape[:2]
    ny = int(h * (1 - nearfield_frac))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, ny), (w, h), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.05, frame, 0.95, 0, frame)
    for x in (w // 3, 2 * w // 3):
        cv2.line(frame, (x, ny), (x, h), (90, 90, 90), 1)
    cv2.line(frame, (0, ny), (w, ny), (150, 150, 150), 1)
    for d in dets:
        c = BOX_BGR.get(d.cls_name, (200, 200, 200))
        cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), c, 2)
        label = f"{d.cls_name} {d.confidence:.2f}"
        cv2.putText(frame, label, (int(d.x1), int(d.y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return frame


# ---------- synthetic demo source (no camera, no model) ----------
def demo_floor():
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        s = int(38 + 66 * (y / H))
        bg[y, :] = (s, s - 6, s - 12)
    for x in range(0, W, 64):
        cv2.line(bg, (x, 0), (int(W / 2 + (x - W / 2) * 2.2), H), (54, 51, 47), 1)
    return bg


def demo_scene(t):
    """Deterministic loop: one object at a time approaches, cycling classes so the
    dashboard continuously shows CRUISE -> STEER / STOP-REVERSE transitions."""
    classes = ["cord", "small_toy", "shoe", "pet"]
    period = 96
    idx = (t // period) % len(classes)
    local = (t % period) / period
    if local < 0.18:                       # gap between objects -> clear floor
        return []
    cls = classes[idx]
    hard = cls in ("cord", "small_toy")
    cx = W * 0.5 if hard else W * 0.63
    y = H * (0.22 + 0.7 * ((local - 0.18) / 0.82))     # far -> near
    bw = {"cord": 0.06, "small_toy": 0.10, "shoe": 0.17, "pet": 0.15}[cls] * W
    bh = {"cord": 0.05, "small_toy": 0.10, "shoe": 0.11, "pet": 0.20}[cls] * H
    return [Detection(cls, 0.93, cx - bw / 2, y - bh / 2, cx + bw / 2, y + bh / 2)]


# ---------- worker ----------
def worker(mode, source, weights, conf):
    ctrl = AvoidanceController(W, H, RobotParams())
    detector = None
    cap = None

    if mode in ("live", "video"):
        try:
            from infer.detector import ObstacleDetector
            detector = ObstacleDetector(weights, conf=conf)
            cap = cv2.VideoCapture(0 if mode == "live" else source)
            if not cap.isOpened():
                raise RuntimeError("capture failed to open")
        except Exception as e:
            print(f"[server] {mode} mode unavailable ({e}); "
                  f"falling back to synthetic DEMO mode.")
            mode = "demo"
            if cap:
                cap.release()
            cap = None

    shown_mode = {"live": "LIVE", "video": "VIDEO", "demo": "DEMO"}[mode]
    seq, t, fps, last = 0, 0, 0.0, time.time()

    while True:
        if mode == "demo":
            frame = demo_floor()
            dets = demo_scene(t)
            time.sleep(1 / 20)
        else:
            ok, frame = cap.read()
            if not ok:
                if mode == "video":
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # loop the clip
                    continue
                time.sleep(0.05)
                continue
            frame = cv2.resize(frame, (W, H))
            dets = detector.detect(frame)

        cmd = ctrl.step(dets)
        frame = draw_light(frame, dets, ctrl.p.nearfield_frac)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-3, now - last)); last = now
        seq = (seq + 1) & 0xFF
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        tel = {
            "mode": shown_mode, "action": cmd.action.value,
            "color": ACTION_RGB.get(cmd.action.value, "#e6edf3"),
            "linear": round(cmd.linear, 3), "angular": round(cmd.angular, 3),
            "v_left": round(cmd.v_left, 3), "v_right": round(cmd.v_right, 3),
            "clearance": {k: round(v, 3) for k, v in cmd.zone_clearance.items()},
            "trigger": cmd.trigger, "reason": cmd.reason,
            "estop": cmd.action.value in ("STOP", "REVERSE"),
            "fps": round(fps, 1), "frame": cmd.to_frame(seq).hex(),
            "dets": [d.cls_name for d in dets],
        }
        with state["lock"]:
            state["jpeg"] = buf.tobytes()
            state["tel"] = tel
        t += 1


# ---------- flask ----------
app = Flask(__name__)


@app.route("/")
def index():
    return send_file(os.path.join(HERE, "dashboard.html"))


@app.route("/video")
def video():
    def gen():
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            with state["lock"]:
                jpg = state["jpeg"]
            if jpg is not None:
                yield boundary + jpg + b"\r\n"
            time.sleep(1 / 30)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/telemetry")
def telemetry():
    def gen():
        while True:
            with state["lock"]:
                tel = dict(state["tel"])
            if tel:
                yield f"data: {json.dumps(tel)}\n\n"
            time.sleep(1 / 15)
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic scene, no camera/model")
    ap.add_argument("--source", default=None, help="video file instead of webcam")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--port", type=int, default=5001)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    mode = "demo" if args.demo else ("video" if args.source else "live")
    th = threading.Thread(target=worker,
                          args=(mode, args.source, args.weights, args.conf),
                          daemon=True)
    th.start()
    print(f"[server] mode={mode}  ->  http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
