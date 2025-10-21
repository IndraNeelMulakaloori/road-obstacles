## Simple inference script to test YOLOv8 model on a sample image
import argparse
from ultralytics import YOLO
import cv2 as cv

def run_inference(model_path, image_path, save_output=True):
    # Load YOLO model
    model = YOLO(model_path)

    # Run inference
    results = model(image_path, save=save_output)

    # Print predictions
    for r in results:
        boxes = r.boxes.xyxy  # Bounding boxes
        confs = r.boxes.conf  # Confidence scores
        classes = r.boxes.cls # Class IDs
        class_names = model.names  # Class label mapping

        print("\nDetected objects:")
        for cls, conf, box in zip(classes, confs, boxes):
            class_label = class_names[int(cls)]
            print(f"Class: {class_label}, Confidence: {float(conf):.2f}, Box: {box.tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 inference script on a sample image.")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLOv8 model (.pt)")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--nosave", action="store_true", help="Do not save output image")

    args = parser.parse_args()
    run_inference(args.model, args.image, save_output=not args.nosave)
