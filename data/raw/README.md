# Dataset Structure

Place your training images in the following folders:

```
data/raw/
├── awake/
│   ├── image_001.jpg
│   ├── image_002.png
│   └── ...
└── sleeping/
    ├── image_001.jpg
    ├── image_002.png
    └── ...
```

## Data Requirements

- **Image Formats**: JPG, JPEG, PNG, BMP
- **Recommended Resolution**: 1280x720 or higher
- **Minimum Images**: 500+ per class for good results
- **Aspect Ratio**: Any (will be resized to 128x128)

## Data Collection Guidelines

See [DATA_COLLECTION_GUIDELINES.md](../../docs/DATA_COLLECTION_GUIDELINES.md) for detailed recommendations on:
- Camera positioning
- Lighting conditions
- Pose variations
- Dataset diversity
- Quality standards

## Quick Setup

1. Create folders: `data/raw/awake/` and `data/raw/sleeping/`
2. Place awake face images in `awake/` folder
3. Place sleeping face images in `sleeping/` folder
4. Run validation: `python scripts/validate_dataset.py --data-dir data/raw`

## Sample Data for Testing

For initial testing, you can use 10-20 images per class to verify the pipeline works before collecting the full dataset.
