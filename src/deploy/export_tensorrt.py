"""
Build an INT8 TensorRT engine from the ONNX graph. RUN THIS ON THE JETSON --
TensorRT and pycuda ship with JetPack; they are not pip-installable on a laptop.

    # on the Jetson:
    python src/deploy/export_tensorrt.py \
        --onnx best.onnx --engine best_int8.engine \
        --calib-dir datasets/floor/images/val --precision int8

Why INT8:
  * INT8 vs FP16 roughly halves latency and memory on the Jetson's tensor cores
    for a small accuracy give-back -- the right trade for a battery robot.
  * INT8 needs *calibration*: we feed a few hundred representative floor images
    through an EntropyCalibrator so TensorRT can pick per-tensor scales. Garbage
    calibration data => garbage quantization, so we calibrate on real val images.
  * Always re-measure mAP after quantizing and confirm hard-avoid recall didn't
    fall off a cliff; that check is in src/eval/benchmark.py.

This file documents the quantization pipeline as well as building an engine.
"""
from __future__ import annotations
import argparse, glob, os


def build_calibrator(calib_dir, imgsz, cache="calib.cache", batch=8):
    import tensorrt as trt
    import numpy as np
    import cv2
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa

    files = sorted(glob.glob(os.path.join(calib_dir, "*.jpg")) +
                   glob.glob(os.path.join(calib_dir, "*.png")))
    if not files:
        raise SystemExit(f"no calibration images in {calib_dir}")

    class Entropy(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.files = files
            self.idx = 0
            self.batch = batch
            self.device = cuda.mem_alloc(batch * 3 * imgsz * imgsz * 4)

        def get_batch_size(self):
            return self.batch

        def _load(self, path):
            img = cv2.imread(path)
            img = cv2.resize(img, (imgsz, imgsz))[:, :, ::-1]  # BGR->RGB
            img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
            return np.ascontiguousarray(img)

        def get_batch(self, names):
            if self.idx + self.batch > len(self.files):
                return None
            batch = np.stack([self._load(f) for f in
                              self.files[self.idx:self.idx + self.batch]])
            cuda.memcpy_htod(self.device, np.ascontiguousarray(batch))
            self.idx += self.batch
            return [int(self.device)]

        def read_calibration_cache(self):
            return open(cache, "rb").read() if os.path.exists(cache) else None

        def write_calibration_cache(self, data):
            open(cache, "wb").write(data)

    return Entropy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--engine", default="best_int8.engine")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--precision", choices=["fp16", "int8"], default="int8")
    ap.add_argument("--calib-dir", default=None)
    ap.add_argument("--workspace", type=int, default=2)  # GiB
    args = ap.parse_args()

    import tensorrt as trt
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise SystemExit("failed to parse ONNX")

    config = builder.create_builder_config()
    config.max_workspace_size = args.workspace * (1 << 30)
    if args.precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        if not args.calib_dir:
            raise SystemExit("--calib-dir required for int8")
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = build_calibrator(args.calib_dir, args.imgsz)

    engine = builder.build_serialized_network(network, config)
    with open(args.engine, "wb") as f:
        f.write(engine)
    print(f"wrote {args.precision} engine -> {args.engine}")
    print("now benchmark it: python src/eval/benchmark.py --engine", args.engine)


if __name__ == "__main__":
    main()
