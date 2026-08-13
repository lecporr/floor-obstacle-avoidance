"""
Reactive obstacle-avoidance controller.

This is the bridge between the perception model (a CNN running on the Jetson)
and the drive system (a differential-drive base commanded by an MCU/RTOS motor
controller). Perception answers "what is on the floor and where"; this module
answers "what should the wheels do about it" and emits a compact command frame
of the kind you would push over UART/CAN to the motor controller.

It is deliberately dependency-light (numpy only) so it runs and unit-tests
without the vision stack, and so it is realistic to imagine this exact logic
cross-compiled to run beside the motor controller.

Coordinate / sign conventions
------------------------------
* Image origin is top-left. A detection whose bounding box *bottom edge* is low
  in the frame (large y) is physically close to the robot -- the near field.
* Differential drive: linear velocity v (m/s) forward positive; angular
  velocity omega (rad/s) positive = counter-clockwise = a LEFT turn.
      v_right = v + omega * wheel_base / 2
      v_left  = v - omega * wheel_base / 2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import struct


class Action(str, Enum):
    CRUISE = "CRUISE"
    STEER_LEFT = "STEER_LEFT"
    STEER_RIGHT = "STEER_RIGHT"
    STOP = "STOP"
    REVERSE = "REVERSE"


@dataclass
class Detection:
    """A single perception output, in pixel coordinates."""
    cls_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def bottom(self) -> float:
        return max(self.y1, self.y2)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)


@dataclass
class RobotParams:
    max_linear: float = 0.35        # m/s, typical robot-vacuum cruise
    max_angular: float = 2.0        # rad/s
    wheel_base: float = 0.24        # m, wheel-to-wheel track
    cruise_frac: float = 0.85       # fraction of max_linear used when path clear
    # near-field band: only the lower `nearfield_frac` of the frame is treated
    # as "in front of the robot right now". Objects higher up are far away.
    nearfield_frac: float = 0.45


# Default per-class policy. Mirrors configs/obstacles.yaml so the controller is
# self-contained for tests; load_policies() can override from the YAML.
DEFAULT_POLICIES = {
    "hard_avoid":  dict(stop_distance_frac=0.55, berth_frac=0.35, reverse=True),
    "steer_around": dict(stop_distance_frac=0.80, berth_frac=0.15, reverse=False),
}
DEFAULT_CLASS_POLICY = {
    "cord": "hard_avoid",
    "small_toy": "hard_avoid",   # small hard toy (block/car/figure): ingestion/jam hazard
    "pet_waste": "hard_avoid",   # optional self-captured hazard class
    "shoe": "steer_around",
    "sock": "steer_around",
    "pet_bowl": "steer_around",
    "toy": "steer_around",       # large soft toy (teddy bear, ball): just route around
    "pet": "steer_around",
}


@dataclass
class AvoidanceCommand:
    action: Action
    linear: float                       # m/s
    angular: float                      # rad/s (+ = left/CCW)
    v_left: float                       # m/s wheel setpoint
    v_right: float                      # m/s wheel setpoint
    zone_clearance: dict = field(default_factory=dict)   # left/center/right in [0,1]
    trigger: Optional[str] = None       # class that drove the decision
    reason: str = ""

    def to_frame(self, seq: int = 0) -> bytes:
        """
        Serialize to a fixed 10-byte control frame, the sort of packet the Jetson
        would hand to the RTOS motor controller each cycle (think one CAN frame):
            byte 0      action code
            bytes 1-2   v_left   (int16, mm/s,   big-endian)
            bytes 3-4   v_right  (int16, mm/s,   big-endian)
            bytes 5-6   angular  (int16, mrad/s, big-endian)
            byte 7      flags    (bit0 = e-stop / hard-avoid engaged)
            byte 8      sequence (rolling counter, wraps at 256)
            byte 9      checksum (sum of bytes 0-8, mod 256)
        Kept tiny and fixed-width on purpose: this is the perception->MCU boundary.
        """
        def clamp16(x):
            return int(max(-32768, min(32767, x)))
        code = list(Action).index(self.action)
        vl = clamp16(self.v_left * 1000)
        vr = clamp16(self.v_right * 1000)
        w = clamp16(self.angular * 1000)
        estop = 1 if self.action in (Action.STOP, Action.REVERSE) else 0
        body = struct.pack(">BhhhBB", code, vl, vr, w, estop, seq & 0xFF)
        checksum = sum(body) & 0xFF
        return body + bytes([checksum])


def _wheels(linear: float, angular: float, wheel_base: float):
    v_right = linear + angular * wheel_base / 2.0
    v_left = linear - angular * wheel_base / 2.0
    return v_left, v_right


class AvoidanceController:
    """
    Turns a list of Detections into one AvoidanceCommand per frame.

    Strategy (classic reactive layer -- fast, deterministic, no planning):
      1. Split the near-field into left / center / right corridors.
      2. Score each corridor's clearance from the detections that fall in it,
         weighted by proximity (how low in the frame) and class policy berth.
      3. If a hard-avoid hazard sits in the center near field -> STOP/REVERSE
         and rotate toward the clearer side.
      4. Else if the center corridor is blocked -> steer toward the clearer side.
      5. Else -> cruise straight.
    Hysteresis on the steering direction prevents left/right dithering when two
    corridors are nearly tied.
    """

    def __init__(self, frame_w: int, frame_h: int,
                 params: RobotParams = None,
                 class_policy: dict = None,
                 policies: dict = None):
        self.w = frame_w
        self.h = frame_h
        self.p = params or RobotParams()
        self.class_policy = class_policy or DEFAULT_CLASS_POLICY
        self.policies = policies or DEFAULT_POLICIES
        self._last_turn = 0.0   # for hysteresis: sign of last angular command

    def _zone_of(self, cx: float) -> str:
        third = self.w / 3.0
        if cx < third:
            return "left"
        if cx > 2 * third:
            return "right"
        return "center"

    def _policy_for(self, cls_name: str) -> dict:
        tier = self.class_policy.get(cls_name, "steer_around")
        return self.policies.get(tier, self.policies["steer_around"])

    def step(self, detections) -> AvoidanceCommand:
        near_y = self.h * (1.0 - self.p.nearfield_frac)
        clearance = {"left": 1.0, "center": 1.0, "right": 1.0}
        hazard = None  # (detection, policy) if a hard-avoid is dangerously close

        for d in detections:
            if d.bottom < near_y:
                continue  # too far away to matter this frame
            pol = self._policy_for(d.cls_name)
            # proximity in [0,1]: 0 at the near-field boundary, 1 at frame bottom
            prox = (d.bottom - near_y) / max(1.0, (self.h - near_y))
            prox = min(1.0, max(0.0, prox))
            # object apparent width also implies closeness
            size = min(1.0, d.width / (self.w * 0.6))
            occupancy = min(1.0, 0.6 * prox + 0.4 * size + pol["berth_frac"])
            zone = self._zone_of(d.cx)
            clearance[zone] = min(clearance[zone], 1.0 - occupancy)

            is_hard = self.class_policy.get(d.cls_name) == "hard_avoid"
            close_enough = prox >= (1.0 - pol["stop_distance_frac"])
            if is_hard and zone == "center" and close_enough:
                if hazard is None or prox > hazard[2]:
                    hazard = (d, pol, prox)

        # ---- decide ----
        if hazard is not None:
            d, pol, _ = hazard
            turn_dir = 1.0 if clearance["left"] >= clearance["right"] else -1.0
            self._last_turn = turn_dir
            linear = -0.15 * self.p.max_linear if pol["reverse"] else 0.0
            angular = turn_dir * self.p.max_angular
            vl, vr = _wheels(linear, angular, self.p.wheel_base)
            act = Action.REVERSE if pol["reverse"] else Action.STOP
            return AvoidanceCommand(
                act, linear, angular, vl, vr, clearance,
                trigger=d.cls_name,
                reason=f"{d.cls_name} (hard-avoid) in center near-field; "
                       f"{'reversing and ' if pol['reverse'] else ''}rotating "
                       f"{'left' if turn_dir > 0 else 'right'} toward clearer side",
            )

        center = clearance["center"]
        if center >= 0.6:
            # clear ahead -> cruise, with a gentle bias to re-center steering
            self._last_turn = 0.0
            linear = self.p.cruise_frac * self.p.max_linear
            vl, vr = _wheels(linear, 0.0, self.p.wheel_base)
            return AvoidanceCommand(
                Action.CRUISE, linear, 0.0, vl, vr, clearance,
                reason="center corridor clear; cruising",
            )

        # center partially blocked -> steer toward the clearer flank
        left, right = clearance["left"], clearance["right"]
        if abs(left - right) < 0.1 and self._last_turn != 0.0:
            turn_dir = self._last_turn          # hysteresis: keep prior direction
        else:
            turn_dir = 1.0 if left >= right else -1.0
        self._last_turn = turn_dir
        # slow down proportionally to how blocked the center is
        linear = self.p.max_linear * (0.3 + 0.5 * center)
        angular = turn_dir * self.p.max_angular * (0.6 * (1.0 - center))
        vl, vr = _wheels(linear, angular, self.p.wheel_base)
        act = Action.STEER_LEFT if turn_dir > 0 else Action.STEER_RIGHT
        return AvoidanceCommand(
            act, linear, angular, vl, vr, clearance,
            reason=f"center corridor {center:.2f} clear; steering "
                   f"{'left' if turn_dir > 0 else 'right'} (L={left:.2f} R={right:.2f})",
        )
