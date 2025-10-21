# On-Road Obstacles Detection & Distance Estimation

This project focuses on detecting **traffic cones**, **stop signs**, and **barrier-like structures** (e.g., traffic lights, billboards, road signs) using an ensemble of YOLOv8 models. The system also estimates the distance to each detected object using geometric heuristics and renders the annotated results.



##  Key Features

- **Fine-tuned YOLOv8 model** for cone and barrier detection on **Google Colab GPU**
- **Pretrained YOLOv8 COCO model** used for stop sign detection 
- **Confidence-based filtering** to suppress false positives
- **Simple geometric distance estimation** based on bounding box height
- **Qualitative and FPS-based benchmarking** before and after optimization
- Support for model export (ONNX) and benchmarking on CPU/GPU

               






## Inference Example

This is baseline model script using `yolov8n.pt` for object recognition

```bash
# Run inference on a single image
python inference/testing_inference.py --model yolov8n.pt --image ../testing_samples/test_image.jpg
```

`Ensembled model recognition`
This is custom model script using **ensembled model** for object recognition
```bash
# Run inference using ensembled model on sample images
 python main.py --image_dir testing_samples --save_dir runs/detect/predict
```
`--image_dir` and `--save_dir` can be changed wrt to user.
## Qualitative Results
- Cone ![Cone](results/val_filtered/cone.jpg)
- False Postive Cone ![False Positives Cone](results/val_filtered/false_positives_cone.jpg)
- Stop sign ![Stop sign](results/val_filtered/stop_sign.jpg)
- Barrier(Traffic Signal) ![Barrier](results/val_filtered/traffic_signal_barrier.jpg)
## Performance Metrics

| Model Type         | Device | FPS | Notes                               |
| ------------------ | ------ | --- | ----------------------------------- |
| YOLOv8 (baseline)  | CPU    | 15.78  | Default fine-tuned model            |
| YOLOv8 (baseline)  | Colab GPU    | 82.33  | Inference with torch CUDA           |
| ONNX (quantized)   | CPU    | 113.24   | Limited ONNXRuntime support (Ryzen) |
| ONNX (quantized) | Colab GPU    | 123.76 |  ONNX Google Colab GPU     |

## Dataset Info 


- Source: [BDD100K from kaggle](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k) , [Roboflow barrier objects](https://universe.roboflow.com/fsevval/traffic-sign-guy19), [Roboflow cone](https://universe.roboflow.com/yolo-4qrlm/traffic-cones-hof8h)

- Only a filtered subset was used during fine-tuning.

- Dataset files are not uploaded to this repo due to size constraints.


## Downloading Model Weights
- Custom Trained Model :
[Yolo v8 finetuned model](https://drive.google.com/file/d/1k5MoSFBSfIteFOSHUjqEFV6XWUtOrHkY/view?usp=drive_link)
- Optimised ONNX model : 
[Optimised model](https://drive.google.com/file/d/1AWTit5bLZBcYCQMHU86tkSthA6TM2hOT/view?usp=drive_link)

## Limitations 
- In general, **barrier** class includes a superset of traffic objects like signs, billboards, and signals.

- Some false positives are still present, especially for traffic lights and signs being misclassified as barriers. These are suppressed using a simple confidence threshold.

## Submission Note

All code, results, and logs are committed to this repository. The trained weights are linked above via [Drive](https://drive.google.com/file/d/1k5MoSFBSfIteFOSHUjqEFV6XWUtOrHkY/view?usp=drive_link)


## Contact info section 
- Name : Venkata Sai Sri Indraneel Mulakaloori
- Contact number : +12403546811 , +917095849219
- Email address : indraneelmulakaloori@gmail.com
