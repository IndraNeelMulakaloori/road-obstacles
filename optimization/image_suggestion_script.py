## Script to suggest 5 best images from BDD100k dataset based on bounding box criteria
import os, glob
from ultralytics import YOLO



custom_model_path = "model/yolov8_cone_barrier_best.pt"
model = YOLO(custom_model_path)  #custom model
candidates = []
img_dir = "data/dataset/bdd100k/bdd100k/images/100k/val" # Change to your BDD100k validation images path

for path in glob.glob(os.path.join(img_dir, "*.jpg")):
    result = model(path, verbose=False)[0]
    if len(result.boxes) >= 2:
        candidates.append(path)
        if len(candidates) >= 5:
            break

print("Suggested test images:\n", "\n".join(candidates))
