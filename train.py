"""
train.py — Fine-tune YOLOv8s on the PPE / Construction Safety dataset.

Run from the repo root:
    python train.py

Requirements: see requirements.txt
Hardware:     NVIDIA GPU with >= 6 GB VRAM (tested on RTX 4060 Laptop, 8 GB)
"""

from ultralytics import YOLO

if __name__ == '__main__':
    # Load YOLOv8s with pretrained COCO weights.
    # Fine-tuning starts from these weights rather than random initialisation —
    # the backbone already encodes general visual features (edges, shapes, textures)
    # learned from 118 K COCO images. We only need to adapt the head to our 10 classes.
    model = YOLO('yolov8s.pt')

    results = model.train(
        data='dataset/data.yaml',   # path to dataset config (edit if needed)

        # --- Core hyperparameters ------------------------------------------------
        epochs=50,      # full passes through the training set; 50 converges well
                        # on ~2 600 images without overfitting
        batch=16,       # images per gradient update; safe for 8 GB VRAM with YOLOv8s
                        # drop to 8 if you hit an out-of-memory error
        imgsz=640,      # input resolution; YOLOv8's native size

        # --- Paths ---------------------------------------------------------------
        project='runs',
        name='ppe-detection',

        # --- Device --------------------------------------------------------------
        device=0,       # CUDA device index (0 = first GPU)

        verbose=True,
    )

    print("\nTraining complete.")
    print(f"Best weights saved to: {results.save_dir}/weights/best.pt")
