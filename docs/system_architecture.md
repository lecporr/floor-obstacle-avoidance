# System architecture: where perception ends and control begins

This document describes the systems view of a floor-care robot; the pattern
generalizes to other edge-robotics applications.

## Two computers, two responsibilities

A camera-based robot vacuum in this class is almost always **two compute
domains**, and the interesting engineering is at their seam:

| | Perception domain | Control domain |
|---|---|---|
| Silicon | Application processor (ARM Cortex-A), e.g. Jetson | Microcontroller (Cortex-M class) |
| OS | Embedded Linux | RTOS / bare-metal |
| Runs | CNN inference, navigation, Wi-Fi/OTA, app link | Wheel PID, brush/suction drivers, current/temp sensing, safety cutoffs |
| Nature | Learned, probabilistic, ~10–30 Hz | Deterministic, hard-real-time, ~1 kHz |
| This repo | `src/infer/*`, the model | `src/avoidance/controller.py` is the *policy* that targets it |

Why the split matters:

- **Failure isolation.** If perception hangs or returns garbage, the motor
  controller must still enforce safe defaults (coast to stop, honor bump/cliff
  sensors). Safety-critical reflexes never depend on the CNN.
- **Timing.** The wheel loop is hard-real-time; INT8 CNN inference is soft
  real-time. You do not run a 1 kHz PID on Linux, and you do not run a neural net
  on the Cortex-M. Each lives where its timing guarantees are met.
- **Testability.** Because the control policy is pure, deterministic logic
  (`controller.py`, no ML deps), it is unit-tested against pinned scenarios —
  including "cord dead ahead, close" → stop/reverse. See `tests/`.

## The data path, per frame

1. Camera frame → Jetson.
2. `ObstacleDetector` runs YOLOv8n (INT8 TensorRT) → list of `Detection`
   (class, confidence, box).
3. `AvoidanceController.step()` splits the near-field into left/center/right
   corridors, scores clearance weighted by proximity and per-class berth, and
   picks one action: CRUISE / STEER_LEFT / STEER_RIGHT / STOP / REVERSE.
4. It emits a **10-byte control frame** (`AvoidanceCommand.to_frame()`):
   action, `v_left`, `v_right`, angular, an e-stop flag, a rolling sequence
   counter, and a checksum. That's the packet the MCU consumes.
5. The MCU closes the loop: wheel PID to hit `v_left`/`v_right`, while its own
   sensor reflexes (bump, cliff, wheel-drop, over-current) can override at any
   time.

## Product integration assumptions

A production robot commonly separates a Linux-class application processor for
perception and navigation from dedicated microcontrollers for motor and power
subsystems. This project is designed for that boundary: it provides perception
results to the deterministic control domain, and its INT8 model artifact can be
updated independently through an appropriate device-update mechanism.

## Production extensions

- **Temporal filtering / tracking** (e.g. a lightweight tracker or Kalman on box
  centroids) so a single dropped frame doesn't cause a jerk. The current
  controller has steering hysteresis but is otherwise memoryless.
- **Ground-plane calibration** so proximity uses metric distance from a
  homography, not a bottom-of-box heuristic.
- **Sensor fusion** with the cliff/bump/ToF sensors the MCU already reads — the
  CNN should *bias* navigation, never be the sole guardian.
- **A watchdog contract**: if the MCU stops receiving valid frames within N ms,
  it fails safe. The sequence counter and checksum in the frame exist for this.
