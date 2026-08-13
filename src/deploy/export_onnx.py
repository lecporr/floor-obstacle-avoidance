"""
Export trained YOLOv8n weights to ONNX -- the portable graph you carry to the
Jetson, then build a TensorRT engine from (see export_tensorrt.py).

    python src/deploy/export_onnx.py --weights runs/detect/floor_obstacles/weights/best.pt --imgsz 480

We export at imgsz 480 (not 640) on purpose: dropping input resolution is the
single biggest, cheapest latency lever on the edge, and floor obstacles are
large in-frame so recall holds up. Opset 12 + static shapes = a clean TensorRT
build with no dynamic-shape surprises.
"""
from __future__ import annotations
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--opset", type=int, default=12)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    path = model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                        simplify=True, dynamic=False)
    print("exported ONNX:", path)
    print("sanity-check on CPU with onnxruntime, then copy to the Jetson and run "
          "export_tensorrt.py there.")


if __name__ == "__main__":
    main()
