from ultralytics import YOLO
import cv2 as cv 
import os 

class EnsembleYOLODetector:
    def __init__(self,model_configs, device="cpu"):
        """
        model_configs: List of tuples (model_path, target_classes)
        target_classes: List of class names to detect
        """
        ## Load models and their target classes
        self.models = []
        for path, classes in model_configs:
            model = YOLO(path)
            self.models.append((model, classes, model.names))
        self.device = device
        self.output = []
        self.image_path = None
        self.save_path = None
        self.thresholds = {
            "cone": 0.10,
            "barrier": 0.10,
            "stop sign": 0.10,
        }

    def predict(self, image_path, save_path, save=False):
        """
        Perform detection on the image and filter results based on target classes and confidence thresholds.
        image_path: Path to the input image
        save_path: Path to save the output image with detections
        save: Boolean to save the image with detections
        """
        ## Reset previous outputs
        self.image_path = image_path
        self.save_path = save_path
        self.output = []

        ## Ensure image exists
        assert os.path.exists(self.image_path), f"Image not found: {self.image_path}"

        ## Run detection for each model
        for model, target_classes, class_names in self.models:
            results = model(self.image_path, save=save,verbose=False)
            for r in results:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    class_name = class_names[int(cls)]
                    if class_name in target_classes and conf >= self.thresholds[class_name]:
                        self.output.append({
                            "class_name": class_name,
                            "confidence": float(conf),
                            "bbox": box.tolist()
                        })
    
    def draw(self):
        """
          Draw bounding boxes and estimated distances on the image and save it. 
        """
        if not self.output:
                return

        # Approximate focal length in pixels
        focal_length = 850

        # Real-world object heights estimated (meters)
        real_heights = {
            "cone": 0.5,
            "barrier": 1.0,
            "stop sign": 0.75
        }

        img = cv.imread(self.image_path)
        draw_this = False
        
        for obj in self.output:
            x1, y1, x2, y2 = map(int, obj["bbox"])
            class_name = obj["class_name"]
            pixel_height = y2 - y1

            # Estimated distance from the robot using Pinhole cmaera formula
            ## distance = distance = (focal_length * real_height) / pixel_height
            ## Using a trheshold pixel_height to eliminate courrpted distance calculation
            if pixel_height > 45:
                real_height = real_heights.get(class_name, 1.0)
                distance = (focal_length * real_height) / pixel_height
                distance = round(distance, 2)
                label = f"{class_name}, {distance}m"
                print(f"[{class_name}] pixel_height={pixel_height}, distance={distance:.2f}m")
                # Draw
                cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(img, label, (x1, y1 - 10),
                            cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                draw_this = True

            
        # Saving images with bounding boxes with estimated distnaces
        if draw_this:
         cv.imwrite(self.save_path, img)
        
    

