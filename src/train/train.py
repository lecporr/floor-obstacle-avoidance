"""
Fine-tune YOLOv8n on the floor-obstacle dataset.

    python src/train/train.py --data datasets/floor/dataset.yaml --epochs 60

Training choices:
  * YOLOv8n (nano): ~3.2M params. Picked for the Jetson latency/memory budget,
    not for leaderboard mAP. On an edge robot the constraint is the compute
    envelope, so we start at the smallest model that clears the accuracy bar and
    only scale up (yolov8s) if recall on hard-avoid classes is short.
  * imgsz 640 for training; you can export at 480 for a faster engine (see deploy).
  * We track recall on the hard-avoid classes (cord, pet_waste) separately --
    a missed cord is a stall fault, so recall there matters more than mAP overall.
"""
from __future__ import annotations
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to dataset.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="floor_obstacles")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        name=args.name, patience=15, cos_lr=True,
        # mild aug tuned for floor-level, top-down-ish camera:
        degrees=10, translate=0.1, scale=0.4, fliplr=0.5, mosaic=1.0,
    )
    metrics = model.val()
    print("mAP50-95:", round(float(metrics.box.map), 4))
    print("per-class mAP50:", {k: round(v, 3) for k, v in
          zip(model.names.values(), metrics.box.maps.tolist())})
    print("best weights -> runs/detect/%s/weights/best.pt" % args.name)


if __name__ == "__main__":
    main()
