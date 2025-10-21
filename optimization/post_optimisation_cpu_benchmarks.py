## Benchmarking script for post-optimization YOLOv8 ONNX model on CPU
import time, cv2 as cv
import onnxruntime as ort
import numpy as np
import json, os

onnx_model_path = "../model/yolov8_cone_barrier_best.onnx"
image_path = "../testing_samples/test_image.jpg"
benchmarks_path = "../benchmark_logs/"
benchmarks_file = "post_optimisation_cpu_benchmarks.json"

# Create output folder if it doesn't exist
os.makedirs(benchmarks_path, exist_ok=True)

# Load ONNX model
session = ort.InferenceSession(onnx_model_path, providers=["OpenVINOExecutionProvider"])
input_name = session.get_inputs()[0].name

# Load and preprocess image
img = cv.imread(image_path)
img = cv.resize(img, (640, 640))
img_input = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # CHW format

# Warm-up
for _ in range(3):
    _ = session.run(None, {input_name: img_input})

# Benchmark
start = time.time()
for _ in range(100):
    _ = session.run(None, {input_name: img_input})
end = time.time()

fps = 100 / (end - start)
total_time = round(end - start, 2)

# Print 
print(f"ONNX Inference on CPU FPS: {fps:.2f}")

log = {
    "model": onnx_model_path,
    "inference_image": os.path.basename(image_path),
    "framework" : "onnx",
    "imgsz": 640,
    "batch": 1,
    "iterations": 100,
    "fps": round(fps, 2),
    "total_time": total_time
}

with open(os.path.join(benchmarks_path, benchmarks_file), "w") as f:
    json.dump(log, f, indent=4)

print(f"Benchmarks logged at: {benchmarks_path + benchmarks_file}")