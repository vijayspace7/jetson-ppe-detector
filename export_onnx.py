"""
export_onnx.py — Export a trained YOLOv8 .pt model to ONNX format.

Why ONNX?
  ONNX (Open Neural Network Exchange) is a hardware-agnostic intermediate
  representation of the computation graph. It strips away PyTorch's training
  machinery and produces a portable description of the forward pass only.
  TensorRT, ONNX Runtime, OpenVINO, and CoreML all accept ONNX as input,
  so you train once and target any runtime.

Run:
    python export_onnx.py --weights runs/ppe-detection/weights/best.pt

Output:
    runs/ppe-detection/weights/best.onnx  (~42 MB)
"""

import argparse
from ultralytics import YOLO

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--weights',
        type=str,
        default='runs/ppe-detection/weights/best.pt',
        help='Path to trained .pt weights file',
    )
    args = parser.parse_args()

    model = YOLO(args.weights)

    model.export(
        format='onnx',

        # opset=12: version of the ONNX operator spec.
        # TensorRT 10 supports up to opset 17, but 12 is the safe universal
        # baseline — no risk of unsupported ops on any downstream runtime.
        opset=12,

        # simplify=True: runs onnx-simplifier to remove redundant nodes and
        # constant-fold operations that don't depend on input. Produces a
        # cleaner graph that TensorRT parses faster.
        simplify=True,

        imgsz=640,
    )

    print("Export complete. ONNX model saved alongside the .pt file.")
