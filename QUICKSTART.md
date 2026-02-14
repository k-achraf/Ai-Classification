# Sleep Detection System - Quick Start Guide

Complete end-to-end guide to set up and run the sleep detection system.

---

## Prerequisites

- Python 3.9 or higher
- Webcam (for real-time inference)
- GPU recommended for training (NVIDIA with CUDA)

---

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

---

## Step 1: Prepare Dataset

### Option A: Collect Your Own Data

1. Create dataset folders:
```bash
mkdir -p data/raw/awake data/raw/sleeping
```

2. Collect face images:
- **Awake**: 500+ images of people with eyes open
- **Sleeping**: 500+ images of people with eyes closed
- See [DATA_COLLECTION_GUIDELINES.md](docs/DATA_COLLECTION_GUIDELINES.md) for best practices

3. Validate dataset:
```bash
python scripts/validate_dataset.py --data-dir data/raw
```

### Option B: Use Public Dataset

Find datasets like:
- UTKFace
- Labeled Faces in the Wild
- Custom sleep detection datasets

Organize images into `data/raw/awake/` and `data/raw/sleeping/` folders.

---

## Step 2: Train the Model

```bash
python scripts/train.py \
    --data-dir data/raw \
    --output-dir models/checkpoints \
    --epochs 50 \
    --batch-size 32
```

**Training Parameters:**
- `--data-dir`: Path to dataset folder
- `--output-dir`: Where to save trained model
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size (default: 32)
- `--learning-rate`: Learning rate (default: 0.001)

**What happens:**
- Dataset is split 80/20 (train/validation)
- Data augmentation is applied automatically
- Training progress is logged with TensorBoard
- Best model is saved automatically
- Training curves are generated

**Monitor Training:**
```bash
tensorboard --logdir models/checkpoints/logs
```

---

## Step 3: Evaluate the Model

```bash
python scripts/evaluate.py \
    --model-path models/checkpoints/best_model.keras \
    --data-dir data/raw \
    --output-dir results/evaluation
```

**Outputs:**
- Confusion Matrix plot
- Precision, Recall, F1 scores
- ROC Curve
- Error analysis report

---

## Step 4: Real-Time Detection

```bash
python scripts/detect_webcam.py \
    --model-path models/checkpoints/best_model.keras \
    --camera-id 0
```

**Controls:**
- Press `q` to quit
- Press `s` to save current frame
- Press `t` to toggle temporal smoothing

**Options:**
- `--model-path`: Path to trained model
- `--camera-id`: Webcam device ID (default: 0)
- `--confidence-threshold`: Minimum confidence (default: 0.5)
- `--smoothing-window`: Frames for moving average (default: 10)

---

## Project Structure

```
Ai Classification/
├── data/
│   └── raw/
│       ├── awake/          # Place awake face images here
│       └── sleeping/       # Place sleeping face images here
├── docs/
│   ├── MODEL_ARCHITECTURE.md        # CNN architecture details
│   ├── DATA_COLLECTION_GUIDELINES.md # Data collection best practices
│   ├── IMPROVEMENT_ROADMAP.md       # Optimization strategies
│   └── FPS_OPTIMIZATION_GUIDE.md    # Performance tuning
├── models/
│   └── checkpoints/      # Trained models saved here
├── scripts/
│   ├── train.py          # Training script
│   ├── evaluate.py       # Evaluation script
│   └── detect_webcam.py  # Real-time detection
├── src/
│   ├── data/             # Dataset loading and augmentation
│   ├── models/           # CNN model architecture
│   ├── training/         # Training pipeline and callbacks
│   ├── evaluation/       # Evaluation metrics and visualization
│   └── inference/        # Real-time detection logic
└── requirements.txt
```

---

## Expected Performance

**Baseline Model:**
- Training time: ~30-60 minutes (GPU)
- Accuracy: 85-90%
- Inference speed: 20-30 FPS

**After Optimization (see IMPROVEMENT_ROADMAP.md):**
- Accuracy: 95%+
- Inference speed: 30-50 FPS

---

## Troubleshooting

### Dataset Issues
- **Error**: `Class directory not found`
  - **Fix**: Ensure `data/raw/awake/` and `data/raw/sleeping/` folders exist

- **Error**: `No valid images found`
  - **Fix**: Check image formats (JPG, PNG, BMP supported)

### Training Issues
- **Poor Accuracy (<80%)**:
  - Increase dataset size
  - Check data quality
  - Try different learning rates
  - Increase training epochs

- **Overfitting**:
  - Increase dropout rate
  - Add more data augmentation
  - Use L2 regularization (already implemented)

- **GPU Memory Error**:
  - Reduce batch size (try 16 or 8)
  - Reduce image size

### Real-Time Issues
- **Low FPS (<10)**:
  - See [FPS_OPTIMIZATION_GUIDE.md](docs/FPS_OPTIMIZATION_GUIDE.md)
  - Enable frame skipping
  - Reduce detection resolution

- **Poor Detection Accuracy**:
  - Ensure good lighting
  - Face should be clearly visible
  - Check confidence threshold

---

## Next Steps

1. **Improve Model Accuracy**: Follow [IMPROVEMENT_ROADMAP.md](docs/IMPROVEMENT_ROADMAP.md)
2. **Add Anti-Spoofing**: Implement liveness detection (see roadmap)
3. **Optimize for Edge**: Convert to TensorFlow Lite (see roadmap)
4. **Deploy**: Set up production inference pipeline

---

## Support Documentation

- [Architecture Overview](ARCHITECTURE.md)
- [Model Details](docs/MODEL_ARCHITECTURE.md)
- [Metrics Interpretation](docs/METRICS_INTERPRETATION_GUIDE.md)
- [Error Analysis](docs/ERROR_CASE_ANALYSIS.md)
- [Data Quality Checklist](docs/DATASET_QUALITY_CHECKLIST.md)

---

## License

This is a demonstration project. Ensure you have appropriate rights for any datasets used.
