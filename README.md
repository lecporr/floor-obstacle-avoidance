# Floor Obstacle Avoidance for Robotic Vacuums

An embedded edge-robotics reference project for camera-based obstacle avoidance.
A small vision model runs on the robot (Jetson-class ARM-Linux compute), while a
deterministic controller turns its detections into compact motor commands for an
RTOS controller over UART or CAN.

The repository separates learned perception from deterministic motor-control
policy so each can be tested, measured, and deployed within its own constraints.

![scenarios](assets/scenarios.jpg)

*Four scenarios through the real controller: clear floor → cruise; a shoe blocking
center → steer to the clear flank; a cord dead ahead and close → stop, reverse,
rotate away (the pet-vacuum "avoid at all costs" case); a busy scene resolved to a
single wheel command.*

---

## The architecture in one picture

```
   camera ─► [ YOLOv8n, INT8 TensorRT ]  ──detections──►  [ Avoidance controller ]
             Jetson (ARM Cortex-A, Linux)                 (this repo, pure logic)
                                                                    │
                                                     10-byte control frame (v_l, v_r, ω, e-stop)
                                                                    │  UART / CAN
                                                                    ▼
                                                   [ MCU motor controller, RTOS ]
                                                    closed-loop wheel PID, safety cutoffs
```

Perception ("what's on the floor, where") is a learned component and lives on
Linux. Control ("what the wheels do") is deterministic, unit-tested, and belongs
next to the motors. Keeping that split explicit is the systems-engineering story.
See [`docs/system_architecture.md`](docs/system_architecture.md).

---

## Fastest path: one-click dashboard (the "thin client")

Double-click a launcher — it sets up everything on first run and opens a browser
dashboard with the live video, the current motor command, wheel gauges, corridor
clearance, FPS, and the live 10-byte control frame.

- **`run.command`** — LIVE camera. If the webcam can't open, it auto-falls back to
  the synthetic demo so the screen is never blank.
- **`run-demo.command`** — SYNTHETIC demo, no camera or model needed. A scripted
  scene continuously cycles cruise → steer → stop/reverse. Use it when a camera
  or model is unavailable.

macOS Gatekeeper: the first time, if double-click does nothing, right-click the
launcher → Open → Open. Terminal folks can use `./run.sh` or `./run.sh --demo`.
The dashboard lives at http://127.0.0.1:5001.

**Windows:** double-click `run.bat` (live) or `run-demo.bat` (synthetic backup) —
same behavior. Requires Python 3 from python.org with "Add to PATH" checked.

## Quickstart (runs on a laptop, no Jetson required)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Unit-test the control layer (no model needed)
python tests/test_controller.py

# 2. Deterministic scenario figures (no camera needed)
python src/infer/simulate_scene.py --strip --out assets/scenarios.jpg

# 3. Live webcam demo: point it at the floor, watch the command update
python src/infer/live_demo.py --weights yolov8n.pt

# 4. Single image through the full pipeline
python src/infer/detect_image.py --image your_floor.jpg
```

Steps 3–4 work out of the box on stock COCO weights: the COCO→obstacle map in
`src/infer/detector.py` already surfaces pet-relevant classes (dog, cat, bowl,
ball) as avoidance targets, so you can demo end-to-end before fine-tuning.

---

## Training on the custom taxonomy (curated open data)

```bash
# Pull ONLY our classes from Open Images V7 (licensed, no scraping)
python src/data/prepare_dataset.py --max-per-class 800 --out datasets/floor

# Fine-tune YOLOv8n
python src/train/train.py --data datasets/floor/dataset.yaml --epochs 60

# Accuracy + per-class recall (hard-avoid recall matters most)
python src/eval/benchmark.py --weights runs/detect/floor_obstacles/weights/best.pt \
    --data datasets/floor/dataset.yaml
```

Taxonomy and per-class policy live in [`configs/obstacles.yaml`](configs/obstacles.yaml):
`cord` and `small_toy` are **hard-avoid** (stop/reverse/wide berth); shoes, socks,
bowls, large soft toys, pets are **steer-around**. `small_toy` (a hard toy — block,
car, figure — an ingestion/jam hazard) is the one class you capture yourself, since
open datasets have no clean floor-level version at your camera geometry. It's the
clean thing to demo with (hold up a LEGO brick). Full walkthrough:
[`docs/data_capture.md`](docs/data_capture.md). The controller already reserves its
hard-avoid tier, so adding it touches no control logic.

---

## Deploying to the Jetson

```bash
python src/deploy/export_onnx.py --weights runs/.../best.pt --imgsz 480   # laptop
# then, on the Jetson (TensorRT ships with JetPack):
python src/deploy/export_tensorrt.py --onnx best.onnx --engine best_int8.engine \
    --calib-dir datasets/floor/images/val --precision int8
```

INT8 with real-image calibration, re-measured mAP, and a latency/power budget:
[`docs/jetson_deployment.md`](docs/jetson_deployment.md).

---

## Repo layout

```
configs/obstacles.yaml        taxonomy + per-class avoidance policy
src/avoidance/controller.py   the control layer (detections → wheel command + MCU frame)
src/infer/detector.py         YOLO wrapper → Detection objects
src/infer/visualize.py        overlay (boxes, corridors, command banner, clearance bars)
src/infer/detect_image.py     full pipeline on one image
src/infer/live_demo.py        webcam demo
src/infer/simulate_scene.py   deterministic scenario figures
src/data/prepare_dataset.py   curated Open Images V7 pull → YOLO format
src/train/train.py            fine-tune YOLOv8n
src/deploy/export_onnx.py     → ONNX
src/deploy/export_tensorrt.py → INT8 TensorRT engine (run on Jetson)
src/eval/benchmark.py         mAP + latency vs control-loop budget
tests/test_controller.py      6 behavior tests incl. safety-critical cases
demo_runner.html              interactive 5-15 min demo runbook + presenter timer
one_pager.html                single-page technical overview
docs/                         architecture, Jetson deployment, and data capture
```

## What is implemented vs. scaffolded

- **Real and running:** the controller + its tests, the perception→control→overlay
  pipeline, the scenario figures, ONNX export, and the CPU latency harness.
- **Scaffolded for you to run on your hardware:** the Open Images pull, the
  fine-tune, and the on-Jetson TensorRT/INT8 build (TensorRT isn't pip-installable
  off-device). The numbers in the deployment doc marked *projected* must be
  measured on-target with `trtexec`.

The deployment measurements marked *projected* should be validated on the target
hardware before production use.
