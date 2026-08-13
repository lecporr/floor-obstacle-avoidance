"""
Unit tests for the avoidance controller -- pure logic, no vision stack needed.

    python -m pytest tests/ -v      (or)     python tests/test_controller.py

These tests specify behavior and pin down safety-critical cases such as a cord
dead ahead and close to the robot.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from avoidance.controller import (
    AvoidanceController, Detection, RobotParams, Action)

W, H = 640, 480


def ctrl():
    return AvoidanceController(W, H, RobotParams())


def test_clear_path_cruises():
    cmd = ctrl().step([])
    assert cmd.action == Action.CRUISE
    assert cmd.linear > 0
    assert abs(cmd.angular) < 1e-6
    # straight line => equal wheel speeds
    assert abs(cmd.v_left - cmd.v_right) < 1e-6


def test_cord_dead_ahead_close_stops_and_reverses():
    # cord (hard-avoid) low and centered => very close, in the corridor
    d = Detection("cord", 0.9, x1=280, y1=430, x2=360, y2=470)
    cmd = ctrl().step([d])
    assert cmd.action == Action.REVERSE
    assert cmd.linear < 0            # backing off
    assert cmd.trigger == "cord"
    assert abs(cmd.angular) > 0      # rotating away


def test_far_object_ignored():
    # same cord but high in frame (far away) => not near field => cruise
    d = Detection("cord", 0.9, x1=280, y1=60, x2=360, y2=110)
    cmd = ctrl().step([d])
    assert cmd.action == Action.CRUISE


def test_center_block_steers_toward_clear_side():
    # a shoe (steer-around) blocking center-right; left is clear => steer left
    d = Detection("shoe", 0.8, x1=300, y1=360, x2=470, y2=470)
    cmd = ctrl().step([d])
    assert cmd.action in (Action.STEER_LEFT, Action.STEER_RIGHT)
    # right side is more blocked, so it should prefer turning left (CCW, +omega)
    assert cmd.angular > 0
    assert cmd.action == Action.STEER_LEFT


def test_control_frame_roundtrips_and_checksums():
    cmd = ctrl().step([])
    frame = cmd.to_frame()
    assert len(frame) == 10
    assert (sum(frame[:-1]) & 0xFF) == frame[-1]   # checksum valid


def test_hard_avoid_beats_steer_around_when_both_present():
    cord = Detection("cord", 0.9, x1=290, y1=430, x2=350, y2=470)   # hazard, close, center
    shoe = Detection("shoe", 0.9, x1=20, y1=420, x2=120, y2=470)    # left, close
    cmd = ctrl().step([cord, shoe])
    assert cmd.action == Action.REVERSE
    assert cmd.trigger == "cord"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed")
