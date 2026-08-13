"""
Deterministic scenario visualizer for the avoidance controller.

Instead of relying on a live detection, this places labeled obstacles at fixed
positions (as if perception had reported them) and renders the exact command the
controller issues. It visualizes the CONTROL layer, not a detector, and provides
repeatable figures for validating the controller's behavior.

    python src/infer/simulate_scene.py --scenario cord   --out assets/scene_cord.jpg
    python src/infer/simulate_scene.py --scenario shoe   --out assets/scene_shoe.jpg
    python src/infer/simulate_scene.py --scenario clear  --out assets/scene_clear.jpg
    python src/infer/simulate_scene.py --strip           --out assets/scenarios.jpg
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from infer.visualize import draw
from avoidance.controller import AvoidanceController, RobotParams, Detection

W, H = 640, 480

SCENARIOS = {
    "clear": [],
    "cord": [Detection("cord", 0.91, 285, 405, 360, 460)],           # thin, dead ahead, close
    "shoe": [Detection("shoe", 0.86, 300, 350, 470, 455)],           # center-right, close
    "busy": [Detection("cord", 0.88, 150, 300, 210, 350),            # left, mid
             Detection("pet", 0.79, 300, 250, 430, 470),             # center, close
             Detection("toy", 0.75, 520, 380, 600, 450)],            # right, close
}


def floor_bg():
    """A simple perspective-ish floor so the overlay reads as a robot's view."""
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        shade = int(40 + 70 * (y / H))       # brighter toward the bottom (near)
        bg[y, :] = (shade, shade - 6, shade - 12)
    for x in range(0, W, 64):                # faint floorboards
        cv2.line(bg, (x, 0), (int(W / 2 + (x - W / 2) * 2.2), H), (55, 52, 48), 1)
    return bg


def render(scenario):
    ctrl = AvoidanceController(W, H, RobotParams())
    dets = SCENARIOS[scenario]
    cmd = ctrl.step(dets)
    frame = draw(floor_bg(), dets, cmd)
    return frame, cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="cord")
    ap.add_argument("--strip", action="store_true", help="render all scenarios side by side")
    ap.add_argument("--out", default="assets/scene.jpg")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    if args.strip:
        panels = []
        for s in ("clear", "shoe", "cord", "busy"):
            f, cmd = render(s)
            cv2.putText(f, s.upper(), (W - 120, H - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            panels.append(f)
        top = np.hstack(panels[:2]); bot = np.hstack(panels[2:])
        cv2.imwrite(args.out, np.vstack([top, bot]))
    else:
        f, cmd = render(args.scenario)
        cv2.imwrite(args.out, f)
        print(f"{args.scenario}: {cmd.action.value}  {cmd.reason}")
        print("MCU frame:", cmd.to_frame().hex())
    print("saved", args.out)


if __name__ == "__main__":
    main()
