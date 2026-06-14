# Real-Time PPE Detection on NVIDIA Jetson Orin NX

A complete, production-style ML deployment pipeline: fine-tune YOLOv8 on a
construction-site safety dataset, export to ONNX, compile to a TensorRT FP16
engine, and run real-time inference on a Jetson Orin NX at **~17 ms latency**.

![Sample Detection](assets/result.jpg)

---

## Problem Statement

Construction sites require workers to wear Personal Protective Equipment (PPE)
at all times. Manual supervision does not scale. Cloud-based camera systems
introduce latency and require internet connectivity. This project implements an
**edge AI safety monitor**: a camera + inference engine running on-site, in real
time, with no cloud dependency — exactly the use case NVIDIA's Jetson platform
is designed for.

---

## Pipeline

```
[Training — Laptop GPU]
        │
        ▼
  YOLOv8s pretrained
  on COCO (11.2 M params)
        │  fine-tune 50 epochs
        ▼
  best.pt  (22.5 MB)
        │  export_onnx.py
        ▼
  best.onnx  (42.7 MB)        ← hardware-agnostic intermediate format
        │
        │  [copy to Jetson]
        │
        ▼
  trtexec --fp16              ← kernel fusion + FP16 quantisation
        │
        ▼
  best_fp16.engine  (23.7 MB) ← compiled for Jetson Ampere GPU
        │
        ▼
  infer.py  →  bounding boxes + latency
```

---

## Results

### Detection (validation set, 114 images)

| Class | Precision | Recall | mAP@50 |
|---|---|---|---|
| **All** | **0.930** | **0.767** | **0.838** |
| Hardhat | 0.953 | 0.785 | 0.917 |
| NO-Hardhat | 0.952 | 0.652 | 0.708 |
| Safety Vest | 0.995 | 0.878 | 0.941 |
| NO-Safety Vest | 0.978 | 0.698 | 0.818 |
| Mask | 1.000 | 0.903 | 0.955 |
| NO-Mask | 0.885 | 0.649 | 0.703 |
| Person | 0.903 | 0.787 | 0.881 |

> Note: "NO-*" classes (PPE absent) score lower than their "positive" counterparts.
> Detecting the *absence* of an object is fundamentally harder — there is no single
> visual feature to anchor on. This is an expected and well-documented behaviour.

### Inference Latency (Jetson Orin NX, JetPack 6.2)

| Engine | Mean Latency | Throughput |
|---|---|---|
| TensorRT FP32 | — ms | — FPS |
| **TensorRT FP16** | **17.1 ms** | **59.5 FPS** |

> FP32 results: run `benchmark.py` after building `best_fp32.engine` (see below).
> trtexec measurements use random inputs; Python inference with `infer.py`
> adds ~16 ms of pycuda + Python overhead (~33 ms end-to-end).

---

## Hardware

| Component | Detail |
|---|---|
| Training | NVIDIA RTX 4060 Laptop GPU (8 GB VRAM) |
| Deployment | NVIDIA Jetson Orin NX |
| JetPack | 6.2 (L4T R36.5) |
| TensorRT | 10.3.0 |
| CUDA | 12.6 |

---

## Repository Structure

```
.
├── train.py                  # Fine-tune YOLOv8s (run on laptop)
├── export_onnx.py            # Export .pt → .onnx (run on laptop)
├── infer.py                  # TensorRT inference on a single image (Jetson)
├── benchmark.py              # FP32 vs FP16 latency comparison (Jetson)
├── requirements.txt          # Laptop training dependencies
├── requirements_jetson.txt   # Jetson deployment dependencies
└── assets/
    └── result.jpg            # Sample detection output
```

Model weights (`.pt`, `.onnx`) are not committed to the repository.
Download them from the [Releases](../../releases) page.

---

## Setup — Training (Laptop)

**Prerequisites:** Python 3.11, NVIDIA GPU, CUDA driver ≥ 525

```bash
git clone https://github.com/<your-username>/jetson-ppe-detection
cd jetson-ppe-detection

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

**Download dataset** (free Roboflow account required):

```python
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_API_KEY')
project = rf.workspace('roboflow-universe-projects').project('construction-site-safety')
project.version(28).download('yolov8', location='dataset')
```

Dataset: [Construction Site Safety — Roboflow Universe](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety)

**Train:**

```bash
python train.py
```

Training takes ~30 minutes on an RTX 4060. Best weights saved to
`runs/ppe-detection/weights/best.pt`.

**Export to ONNX:**

```bash
python export_onnx.py --weights runs/ppe-detection/weights/best.pt
```

---

## Setup — Deployment (Jetson Orin NX)

### 1. Environment

```bash
python3 -m venv ~/jetson-ppe --system-site-packages
source ~/jetson-ppe/bin/activate
pip install -r requirements_jetson.txt
```

### 2. Install PyTorch for Jetson

PyTorch must be installed from NVIDIA's pre-built aarch64 wheel — standard
PyPI wheels do not include Jetson CUDA support:

```bash
wget https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.4.0a0+3bcc3cddb5.nv24.07.16234504-cp310-cp310-linux_aarch64.whl
pip install torch-2.4.0a0+3bcc3cddb5.nv24.07.16234504-cp310-cp310-linux_aarch64.whl
```

> For JetPack 6.2 (L4T R36.5), cuDNN compatibility symlinks are required.
> See [JetPack 6 cuDNN workaround](#jetpack-6-cudnn-workaround) below.

### 3. Add trtexec to PATH

```bash
echo 'export PATH=$PATH:/usr/src/tensorrt/bin' >> ~/.bashrc
source ~/.bashrc
```

### 4. Copy ONNX model to Jetson

```bash
# From laptop:
scp best.onnx jetson@<JETSON_IP>:~/jetson-ppe/
```

### 5. Build TensorRT engines

**FP16** (recommended — ~2× faster than FP32):

```bash
trtexec \
  --onnx=/home/jetson/jetson-ppe/best.onnx \
  --saveEngine=/home/jetson/jetson-ppe/best_fp16.engine \
  --fp16 \
  --memPoolSize=workspace:4096M
```

**FP32** (baseline for benchmarking):

```bash
trtexec \
  --onnx=/home/jetson/jetson-ppe/best.onnx \
  --saveEngine=/home/jetson/jetson-ppe/best_fp32.engine \
  --memPoolSize=workspace:4096M
```

Engine build takes ~10 minutes. Engines are hardware-specific and cannot be
transferred between different GPU architectures.

### 6. Run inference

```bash
python infer.py test.jpg result.jpg
```

### 7. Benchmark FP32 vs FP16

```bash
python benchmark.py --runs 100
```

---

## JetPack 6 cuDNN Workaround

JetPack 6.2 ships cuDNN 9.x. The PyTorch wheel above was built against cuDNN 8.x.
Create compatibility symlinks so the dynamic linker resolves the references:

```bash
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn.so.9.3.0     /usr/lib/aarch64-linux-gnu/libcudnn.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_cnn.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_cnn_infer.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_ops.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_ops_infer.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_adv.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_adv_infer.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_ops.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_ops_train.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_adv.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_adv_train.so.8
sudo ln -sf /usr/lib/aarch64-linux-gnu/libcudnn_cnn.so.9.3.0  /usr/lib/aarch64-linux-gnu/libcudnn_cnn_train.so.8
sudo ldconfig
```

> Note: PyTorch is only needed on the Jetson if you plan to run additional
> training or use Ultralytics directly. For TensorRT inference (`infer.py`,
> `benchmark.py`), PyTorch is not required.

---

## Key Technical Decisions

**Why YOLOv8s?** The `s` (small) variant balances accuracy and speed for edge
deployment. Larger variants improve mAP marginally but exceed the Jetson's
real-time budget at 640×640.

**Why FP16?** The Jetson Orin NX has dedicated FP16 hardware (Ampere tensor
cores). FP16 halves memory bandwidth and doubles arithmetic throughput with
negligible accuracy loss (<2% mAP drop for detection tasks).

**Why ONNX as an intermediate?** ONNX decouples the training framework
(PyTorch) from the deployment runtime (TensorRT). The same `.onnx` file can
target any hardware — Jetson (TensorRT), Intel NUC (OpenVINO), or mobile
(CoreML) — without retraining.

**Why TensorRT instead of PyTorch on the Jetson?** TensorRT performs layer
fusion, kernel auto-tuning, and precision calibration at compile time. At
inference time, the engine is a sequence of optimised CUDA kernels with no
Python overhead. PyTorch carries the autograd engine, dynamic graph, and Python
runtime — unnecessary weight for a production inference workload.

---

## License

Code: MIT  
Dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) via Roboflow Universe
