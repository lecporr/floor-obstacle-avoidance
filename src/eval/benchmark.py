"""
Two jobs:
  1. Accuracy: run YOLO .val() on the dataset (mAP + per-class, esp. hard-avoid recall).
  2. Latency: time inference and report a throughput/latency table + an edge budget.

    # accuracy (any machine with the dataset):
    python src/eval/benchmark.py --weights runs/.../best.pt --data datasets/floor/dataset.yaml
    # latency of a .pt/.onnx on this machine:
    python src/eval/benchmark.py --weights yolov8n.pt --latency --imgsz 480 --runs 100
    # latency of a TensorRT engine (on the Jetson):
    python src/eval/benchmark.py --engine best_int8.engine --latency

The latency report ties model choice to a control-loop deadline. A vacuum reacting to a cord needs the whole
sense->decide->actuate loop inside ~50-100 ms; perception must fit a fraction of that.
"""
from __future__ import annotations
import argparse, time


def latency_pt(weights, imgsz, runs, warmup=10):
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(weights)
    dummy = (np.random.rand(imgsz, imgsz, 3) * 255).astype("uint8")
    for _ in range(warmup):
        model.predict(dummy, imgsz=imgsz, verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, imgsz=imgsz, verbose=False)
    dt = (time.perf_counter() - t0) / runs
    return dt


def report(dt, label):
    ms = dt * 1000
    fps = 1.0 / dt
    print(f"\n{label}")
    print(f"  mean latency : {ms:7.1f} ms/frame")
    print(f"  throughput   : {fps:7.1f} FPS")
    budget = 60.0  # ms perception budget within a ~100ms control loop
    verdict = "OK" if ms <= budget else "OVER BUDGET -> drop imgsz / go INT8 / smaller model"
    print(f"  control-loop perception budget: {budget:.0f} ms  ->  {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()

    if args.data and args.weights:
        from ultralytics import YOLO
        m = YOLO(args.weights)
        met = m.val(data=args.data, imgsz=args.imgsz)
        print("mAP50-95 :", round(float(met.box.map), 4))
        print("mAP50    :", round(float(met.box.map50), 4))
        print("per-class mAP50:", {k: round(v, 3) for k, v in
              zip(m.names.values(), met.box.maps.tolist())})

    if args.latency:
        if args.engine:
            # On the Jetson: load the TensorRT engine and time it.
            print("Engine latency timing runs on the Jetson via trtexec or a "
                  "pycuda loop; see docs/jetson_deployment.md for the exact command.")
        elif args.weights:
            dt = latency_pt(args.weights, args.imgsz, args.runs)
            report(dt, f"{args.weights} @ {args.imgsz}px (this machine, CPU/GPU as available)")
        else:
            raise SystemExit("give --weights or --engine for latency")


if __name__ == "__main__":
    main()
