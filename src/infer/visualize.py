"""Draw detections, corridor zones, and the avoidance command onto a frame."""
from __future__ import annotations
import cv2

COLOR = {
    "cord": (0, 0, 255), "pet_waste": (0, 0, 255),      # red = hard-avoid
    "shoe": (0, 165, 255), "sock": (0, 165, 255),
    "pet_bowl": (0, 165, 255), "toy": (0, 165, 255), "pet": (0, 255, 255),
}
ACTION_COLOR = {
    "CRUISE": (0, 200, 0), "STEER_LEFT": (0, 200, 200),
    "STEER_RIGHT": (0, 200, 200), "STOP": (0, 0, 255), "REVERSE": (0, 0, 255),
}


def draw(frame, detections, cmd, nearfield_frac=0.45):
    h, w = frame.shape[:2]
    # corridor thirds
    for x in (w // 3, 2 * w // 3):
        cv2.line(frame, (x, int(h * (1 - nearfield_frac))), (x, h), (80, 80, 80), 1)
    # near-field line
    ny = int(h * (1 - nearfield_frac))
    cv2.line(frame, (0, ny), (w, ny), (120, 120, 120), 1)
    cv2.putText(frame, "near field", (6, ny - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (120, 120, 120), 1)

    for d in detections:
        c = COLOR.get(d.cls_name, (200, 200, 200))
        cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), c, 2)
        cv2.putText(frame, f"{d.cls_name} {d.confidence:.2f}",
                    (int(d.x1), int(d.y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

    # command banner
    ac = ACTION_COLOR.get(cmd.action.value, (255, 255, 255))
    cv2.rectangle(frame, (0, 0), (w, 54), (30, 30, 30), -1)
    cv2.putText(frame, f"{cmd.action.value}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, ac, 2)
    cv2.putText(frame, f"v={cmd.linear:+.2f} m/s  w={cmd.angular:+.2f} rad/s  "
                       f"L/R=({cmd.v_left:+.2f},{cmd.v_right:+.2f})",
                (140, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    cv2.putText(frame, cmd.reason[:90], (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    # clearance bars
    for i, z in enumerate(("left", "center", "right")):
        cl = cmd.zone_clearance.get(z, 1.0)
        bx = 10 + i * 70
        cv2.rectangle(frame, (bx, h - 14), (bx + 60, h - 6), (60, 60, 60), -1)
        cv2.rectangle(frame, (bx, h - 14), (bx + int(60 * cl), h - 6),
                      (0, 200, 0) if cl > 0.6 else (0, 140, 220), -1)
        cv2.putText(frame, z[0].upper(), (bx + 26, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return frame
