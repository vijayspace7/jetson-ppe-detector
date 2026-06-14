"""
infer.py — TensorRT FP16 inference on a single image (Jetson Orin NX).

Runs the compiled TensorRT engine directly via the TensorRT Python API and
pycuda — no PyTorch or Ultralytics dependency at inference time.

Usage:
    python infer.py <input_image> [output_image]

Example:
    python infer.py test.jpg result.jpg

Requirements: see requirements_jetson.txt
Hardware:     NVIDIA Jetson Orin NX (JetPack 6, TensorRT 10.x)
"""

import sys
import time

import cv2
import numpy as np
import pycuda.autoinit          # noqa: F401  initialises CUDA context
import pycuda.driver as cuda
import tensorrt as trt

# ── Configuration ─────────────────────────────────────────────────────────────
ENGINE_PATH  = '/home/jetson/jetson-ppe/best_fp16.engine'
INPUT_W      = 640
INPUT_H      = 640
CONF_THRESH  = 0.25
NMS_THRESH   = 0.45

CLASS_NAMES = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask',
    'NO-Safety Vest', 'Person', 'Safety Cone',
    'Safety Vest', 'machinery', 'vehicle',
]

# Green = PPE worn (compliant), Red = PPE missing (violation)
CLASS_COLORS = {
    'Hardhat':        (0, 200,   0),
    'Mask':           (0, 200,   0),
    'Safety Vest':    (0, 200,   0),
    'NO-Hardhat':     (0,   0, 255),
    'NO-Mask':        (0,   0, 255),
    'NO-Safety Vest': (0,   0, 255),
    'Person':         (255, 165,  0),
    'Safety Cone':    (0, 165, 255),
    'machinery':      (128,  0, 128),
    'vehicle':        (128, 128,  0),
}


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(image: np.ndarray) -> np.ndarray:
    """
    BGR uint8 (H, W, 3)  →  float32 NCHW (1, 3, 640, 640)  in [0, 1].

    TensorRT expects:
      - RGB channel order
      - float32 values in [0, 1]
      - shape (N, C, H, W)  — batch first, channels before spatial dims
    """
    img = cv2.resize(image, (INPUT_W, INPUT_H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)        # HWC → CHW
    img = np.expand_dims(img, axis=0)   # CHW → NCHW
    return np.ascontiguousarray(img)


# ── Post-processing ───────────────────────────────────────────────────────────
def postprocess(
    output: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> tuple[list, list, list]:
    """
    Decode the raw TensorRT output tensor into bounding boxes.

    Output shape: (1, 14, 8400)
      - 8400 = 80×80 + 40×40 + 20×20  (three detection scales merged)
      - 14   = 4 box coords (cx, cy, w, h) + 10 class probabilities

    Steps:
      1. Transpose to (8400, 14) — one row per anchor
      2. Find argmax class and its confidence per anchor
      3. Filter anchors below CONF_THRESH
      4. Convert box format: centre (cx,cy,w,h) → corner (x,y,w,h)
      5. Scale coordinates from 640-space back to original image size
      6. Non-Maximum Suppression to remove duplicate detections
    """
    preds = output[0].T                 # (8400, 14)
    scale_x = orig_w / INPUT_W
    scale_y = orig_h / INPUT_H

    boxes, scores, class_ids = [], [], []

    for pred in preds:
        class_scores = pred[4:]
        class_id     = int(np.argmax(class_scores))
        confidence   = float(class_scores[class_id])
        if confidence < CONF_THRESH:
            continue

        cx, cy, w, h = pred[0], pred[1], pred[2], pred[3]
        x1 = int((cx - w / 2) * scale_x)
        y1 = int((cy - h / 2) * scale_y)
        bw = int(w * scale_x)
        bh = int(h * scale_y)

        boxes.append([x1, y1, bw, bh])
        scores.append(confidence)
        class_ids.append(class_id)

    if not boxes:
        return [], [], []

    indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, NMS_THRESH)
    return (
        [boxes[i]     for i in indices],
        [scores[i]    for i in indices],
        [class_ids[i] for i in indices],
    )


# ── Drawing ───────────────────────────────────────────────────────────────────
def draw_detections(
    image: np.ndarray,
    boxes: list,
    scores: list,
    class_ids: list,
) -> np.ndarray:
    for box, score, cid in zip(boxes, scores, class_ids):
        x, y, w, h = box
        name  = CLASS_NAMES[cid]
        color = CLASS_COLORS.get(name, (200, 200, 200))
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x, y - th - 8), (x + tw + 4, y), color, -1)
        cv2.putText(image, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return image


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print("Usage: python infer.py <input_image> [output_image]")
        sys.exit(1)

    image_path  = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else 'result.jpg'

    # 1. Load engine
    logger  = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(ENGINE_PATH, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    # 2. Allocate pinned host buffers and device buffers
    #    Pinned (page-locked) memory enables async DMA transfers to the GPU.
    input_host  = np.empty((1, 3, INPUT_H, INPUT_W), dtype=np.float32)
    output_host = np.empty((1, 14, 8400),             dtype=np.float32)
    input_dev   = cuda.mem_alloc(input_host.nbytes)
    output_dev  = cuda.mem_alloc(output_host.nbytes)
    stream      = cuda.Stream()

    # 3. Wire buffer addresses into the execution context
    context.set_tensor_address('images',  int(input_dev))
    context.set_tensor_address('output0', int(output_dev))

    # 4. Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: could not read '{image_path}'")
        sys.exit(1)
    orig_h, orig_w = image.shape[:2]
    np.copyto(input_host, preprocess(image))

    # 5. Warmup — first inference carries JIT and caching overhead
    cuda.memcpy_htod_async(input_dev, input_host, stream)
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(output_host, output_dev, stream)
    stream.synchronize()

    # 6. Timed inference
    t0 = time.perf_counter()
    cuda.memcpy_htod_async(input_dev, input_host, stream)
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(output_host, output_dev, stream)
    stream.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000

    # 7. Decode and draw
    boxes, scores, class_ids = postprocess(output_host, orig_w, orig_h)
    result = draw_detections(image.copy(), boxes, scores, class_ids)
    cv2.imwrite(output_path, result)

    # 8. Report
    print(f"\nLatency:    {latency_ms:.2f} ms  ({1000/latency_ms:.1f} FPS)")
    print(f"Detections: {len(boxes)}")
    for box, score, cid in zip(boxes, scores, class_ids):
        flag = '✗ VIOLATION' if 'NO-' in CLASS_NAMES[cid] else '✓'
        print(f"  {flag}  {CLASS_NAMES[cid]:<20} conf={score:.3f}  box={box}")
    print(f"\nSaved to:   {output_path}")


if __name__ == '__main__':
    main()
