## Benchmarking script for pre-optimization YOLOv8 model on CPU
import time, cv2 as cv
from ultralytics import YOLO
import json,os

## Paths
custom_model_path = "../model/yolov8_cone_barrier_best.pt"
image_path = "../testing_samples/test_image.jpg"
benchmarks_path = "../benchmark_logs/"
benchmarks_file = "pre_optimisation_cpu_benchmarks.json"


# Create output folder if it doesn't exist
os.makedirs(benchmarks_path, exist_ok=True)

## Image processing
img = cv.imread(image_path)
img = cv.resize(img, (640, 640))

#custom model
model = YOLO(custom_model_path)  

# Warm-up
for _ in range(3):
    _ = model(img)

# Benchmark
start = time.time()
for _ in range(100):
    _ = model(img)
end = time.time()

fps = 100 / (end - start)
total_time = round(end - start, 2)

# Fps printted
print("FPS:", fps)

# Save to JSON
log = {
    "model": custom_model_path,
    "inference_image": os.path.basename(image_path),
    "framework" : "Ultralytics",
    "imgsz": 640,
    "batch": 1,
    "iterations": 100,
    "fps": round(fps, 2),
    "total_time": total_time
}

# Dumping Json
with open(os.path.join(benchmarks_path, benchmarks_file), "w") as f:
    json.dump(log, f, indent=4)

print(f"Benchmarks logged at : {benchmarks_path + benchmarks_file}")