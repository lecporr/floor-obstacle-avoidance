# Jetson deployment: INT8, latency, and the power budget

This guide ties model choice to the control-loop deadline and available battery
power.

## The pipeline

```
best.pt ──export_onnx.py──► best.onnx ──(on Jetson)──► export_tensorrt.py ──► best_int8.engine
 (laptop, imgsz 480)         opset 12, static         INT8 + entropy calibration
```

- **imgsz 480, not 640.** Dropping input resolution is the single cheapest
  latency lever, and floor obstacles are large in-frame so recall holds. Measure
  both; ship the smaller one that clears the recall bar on hard-avoid classes.
- **INT8, not FP16.** On the Jetson's tensor cores INT8 roughly halves latency
  and memory vs FP16 for a small accuracy give-back — the right trade on a
  battery robot. INT8 requires **calibration** on representative images
  (`export_tensorrt.py` uses an `IInt8EntropyCalibrator2` over real val frames);
  bad calibration data yields bad scales, so calibrate on real floor images.
- **Always re-measure after quantizing.** Confirm mAP and, specifically, that
  recall on `cord` / `pet_waste` didn't fall off a cliff. A missed cord is a
  stall fault, so that recall matters more than headline mAP.

## Measuring latency on-target

TensorRT ships with `trtexec`; use it as ground truth:

```bash
trtexec --loadEngine=best_int8.engine --iterations=200 --avgRuns=200
# report "GPU Compute Time" mean/median, and add your pre/post-process time
python src/eval/benchmark.py --engine best_int8.engine --latency
```

## The budget table

The control loop for reacting to a floor hazard wants the whole
sense → decide → actuate path inside roughly **50–100 ms**. Perception must fit a
fraction of that, leaving room for the control frame, the MCU's PID, and
mechanical response.

| Config | Precision | imgsz | Latency / frame | Throughput | Fits ≤60 ms budget? |
|---|---|---|---|---|---|
| This cloud CPU (2 vCPU) — *reference only* | FP32 | 480 | ~108 ms (measured here) | ~9 FPS | ✗ (not the target) |
| Jetson Orin Nano — *projected* | INT8 | 480 | ~5–10 ms | ~100–200 FPS | ✓ comfortably |
| Jetson Orin Nano — *projected* | FP16 | 640 | ~12–20 ms | ~50–80 FPS | ✓ |
| Jetson Nano (older Maxwell) — *projected* | INT8 | 480 | ~25–45 ms | ~20–40 FPS | ~ borderline |

*Projected* rows are engineering estimates from the model size and platform class
and **must be confirmed with `trtexec` on the actual board**. The measured CPU row
shows the unaccelerated baseline and motivates the Jetson + INT8 deployment path.

## Power / thermal, briefly

- The Orin Nano runs in selectable power modes (e.g. 7 W / 15 W). Perception at
  ~10–20 Hz on an INT8 nano model sits well inside the 15 W envelope, and you can
  cap the inference rate to trade FPS for battery — the controller only needs a
  new detection every ~50–100 ms, not every camera frame.
- Decoupling **inference rate** from **camera framerate** is a real lever: run the
  CNN at 15 Hz, run the control loop faster on the last known detections plus the
  MCU's own fast sensors. This keeps average power down without hurting reaction
  time to the cases that matter.

## Model update considerations

A serialized INT8 engine (or ONNX plus an on-device build step) can be delivered
through a device-update pipeline. This supports retraining and deploying improved
models after collecting properly consented field data.
