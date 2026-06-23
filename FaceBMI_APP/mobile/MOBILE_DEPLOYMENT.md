# Mobile deployment

The Windows/PySide6 application cannot be installed directly on Android or iOS.
The mobile application should use a native UI and a mobile inference runtime.

## Export the BMI network

On Windows, run `export_mobile_onnx.bat`. The output is:

```text
mobile/bmi_resnet101_eca.onnx
```

This file contains only the BMI regression network. It does not contain MTCNN.

## Required mobile pipeline

The Android/iOS implementation must preserve this exact contract:

1. Decode the source image and apply its orientation metadata.
2. Convert pixels to RGB.
3. Run MTCNN and select the face with the highest confidence.
4. Reject confidence below 0.90.
5. Add 15% margin and create the same centered square crop as
   `square_crop_with_margin()` in `bmi_core.py`.
6. Resize to 224 x 224 without changing the aspect ratio.
7. Convert to float32 NCHW `[1, 3, 224, 224]` in RGB order and scale to `[0, 1]`.
8. Normalize with mean `[0.485, 0.456, 0.406]` and std
   `[0.229, 0.224, 0.225]`.
9. Run the ONNX model and read the single BMI output.

## Android

Use Kotlin/Java UI plus ONNX Runtime Mobile. Package the ONNX file in the app
assets. MTCNN must be separately implemented/exported (P-Net, R-Net, O-Net),
or replaced only after measuring that the new detector produces compatible boxes.

## iOS

Use Swift/SwiftUI plus ONNX Runtime Mobile, or convert the BMI ONNX model to
Core ML. The same preprocessing rules still apply. iOS builds require macOS and
Xcode for signing and installation.

## Size and performance

ResNet101 is large for a phone. Before a production release, measure FP32 first,
then evaluate FP16 or calibrated INT8 conversion using representative face images.
Quantization must be validated against the PyTorch output; do not accept a model
only because its file is smaller.
