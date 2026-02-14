# Model Checkpoints Directory

Trained models and training artifacts will be saved here by the training script.

**Directory Structure:**
```
models/checkpoints/
├── best_model.keras              # Best model based on validation accuracy
├── final_model.keras             # Model at end of training
├── training_history.pkl          # Training history dictionary
├── model_config.json             # Model configuration
└── logs/                         # TensorBoard logs
    └── [timestamp]/
        ├── events.out.tfevents...
        └── ...
```

**Note:** This directory will be created automatically by the training script if it doesn't exist.
