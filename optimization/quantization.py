## Quantization script to convert a YOLOv8 ONNX model to INT8 precision using ONNX Runtime
from onnxruntime.quantization import quantize_dynamic, QuantType

## Paths
model_input= "../model/yolov8_cone_barrier_best.onnx"
model_output="../model/yolov8_cone_barrier_best-int8.onnx"
quantize_dynamic(
    model_input=model_input,
    model_output=model_output,
    weight_type=QuantType.QInt8
)

print(f"Quantized model saved : {model_output}")
