# test_detector.py

from inference.object_detector_distance_estimator import EnsembleYOLODetector
import os,glob,argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True, help="Path to directory of images")

    parser.add_argument("--save_dir", type=str, help="Path to save output image")
    args = parser.parse_args()
    # Setup: (model_path, set_of_classes)
    model_configs = [
        ("model/yolov8_cone_barrier_best.pt", {"cone", "barrier"}),
        ("yolov8n.pt", {"stop sign"})  # Assumes COCO weights available
    ]

    # img_dir = 'data/dataset/bdd100k/bdd100k/images/100k/val/' # Change it according to your path
    # save_dir = "results/val_filtered" # Change it according to your path
    img_dir = args.image_dir
    save_dir = args.save_dir
    if save_dir == "":
        save_dir = "."
    ## Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    detector = EnsembleYOLODetector(model_configs)
    img_paths = glob.glob(os.path.join(img_dir, "*.jpg"))
    print(f"Found {len(img_paths)} images in val set.")

    for i, img_path in enumerate(img_paths):
            save_path = os.path.join(save_dir, f"val_{i}.jpg")
            detector.predict(img_path,save_path)
            detector.draw()

            if(i % 100 == 0):
                    print("Processed 100 images")
            

    print("Finished running inference on val set.")
    print(f"Results saved to {save_dir}")

if __name__ == "__main__":
    main()