#!/usr/bin/env python3

import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def check_dependencies():
    logger.info("Checking Python dependencies...")
    
    required_packages = {
        'tensorflow': 'tensorflow',
        'numpy': 'numpy',
        'cv2': 'opencv-python',
        'sklearn': 'scikit-learn',
        'PIL': 'pillow',
        'matplotlib': 'matplotlib'
    }
    
    missing = []
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
            logger.info(f"  ✓ {package_name}")
        except ImportError:
            logger.error(f"  ✗ {package_name} - NOT INSTALLED")
            missing.append(package_name)
    
    if missing:
        logger.error(f"\nMissing packages: {', '.join(missing)}")
        logger.error("Run: pip install -r requirements.txt")
        return False
    
    logger.info("✓ All dependencies installed\n")
    return True

def check_project_structure():
    logger.info("Checking project structure...")
    
    required_dirs = [
        'src/data',
        'src/models',
        'src/training',
        'src/evaluation',
        'src/inference',
        'scripts',
        'docs',
        'data/raw',
        'models/checkpoints'
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        full_path = Path(dir_path)
        if full_path.exists():
            logger.info(f"  ✓ {dir_path}/")
        else:
            logger.error(f"  ✗ {dir_path}/ - NOT FOUND")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        logger.error(f"\nMissing directories: {', '.join(missing_dirs)}")
        return False
    
    logger.info("✓ Project structure complete\n")
    return True

def check_source_files():
    logger.info("Checking source files...")
    
    required_files = {
        'src/data/dataset_loader.py': 'Dataset loader',
        'src/data/data_augmentation.py': 'Data augmentation',
        'src/models/sleep_detection_model.py': 'CNN model',
        'src/training/train_model.py': 'Training pipeline',
        'src/training/callbacks.py': 'Training callbacks',
        'src/training/visualization.py': 'Training visualization',
        'src/evaluation/evaluate_model.py': 'Evaluation logic',
        'src/evaluation/visualization.py': 'Evaluation visualization',
        'src/inference/realtime_detector.py': 'Real-time detector',
        'scripts/train.py': 'Training script',
        'scripts/evaluate.py': 'Evaluation script',
        'scripts/detect_webcam.py': 'Webcam detection script',
        'scripts/validate_dataset.py': 'Dataset validation'
    }
    
    missing_files = []
    for file_path, description in required_files.items():
        full_path = Path(file_path)
        if full_path.exists():
            logger.info(f"  ✓ {file_path}")
        else:
            logger.error(f"  ✗ {file_path} - {description} NOT FOUND")
            missing_files.append(file_path)
    
    if missing_files:
        logger.error(f"\nMissing files: {', '.join(missing_files)}")
        return False
    
    logger.info("✓ All source files present\n")
    return True

def check_documentation():
    logger.info("Checking documentation...")
    
    required_docs = {
        'QUICKSTART.md': 'Quick start guide',
        'ARCHITECTURE.md': 'System architecture',
        'docs/MODEL_ARCHITECTURE.md': 'Model architecture details',
        'docs/DATA_COLLECTION_GUIDELINES.md': 'Data collection guide',
        'docs/IMPROVEMENT_ROADMAP.md': 'Improvement roadmap',
        'docs/FPS_OPTIMIZATION_GUIDE.md': 'FPS optimization guide',
        'docs/METRICS_INTERPRETATION_GUIDE.md': 'Metrics guide',
        'docs/ERROR_CASE_ANALYSIS.md': 'Error analysis guide',
        'requirements.txt': 'Python dependencies'
    }
    
    missing_docs = []
    for doc_path, description in required_docs.items():
        full_path = Path(doc_path)
        if full_path.exists():
            logger.info(f"  ✓ {doc_path}")
        else:
            logger.error(f"  ✗ {doc_path} - {description} NOT FOUND")
            missing_docs.append(doc_path)
    
    if missing_docs:
        logger.warning(f"\nMissing documentation: {', '.join(missing_docs)}")
    else:
        logger.info("✓ All documentation present\n")
    
    return len(missing_docs) == 0

def test_imports():
    logger.info("Testing module imports...")
    
    try:
        from src.data.dataset_loader import DatasetLoader
        logger.info("  ✓ DatasetLoader")
    except ImportError as e:
        logger.error(f"  ✗ DatasetLoader: {e}")
        return False
    
    try:
        from src.models.sleep_detection_model import SleepDetectionCNN, create_sleep_detection_model
        logger.info("  ✓ SleepDetectionCNN")
    except ImportError as e:
        logger.error(f"  ✗ SleepDetectionCNN: {e}")
        return False
    
    try:
        from src.training.train_model import ModelTrainer
        logger.info("  ✓ ModelTrainer")
    except ImportError as e:
        logger.error(f"  ✗ ModelTrainer: {e}")
        return False
    
    try:
        from src.evaluation.evaluate_model import ModelEvaluator
        logger.info("  ✓ ModelEvaluator")
    except ImportError as e:
        logger.error(f"  ✗ ModelEvaluator: {e}")
        return False
    
    try:
        from src.inference.realtime_detector import RealTimeSleepDetector
        logger.info("  ✓ RealTimeSleepDetector")
    except ImportError as e:
        logger.error(f"  ✗ RealTimeSleepDetector: {e}")
        return False
    
    logger.info("✓ All modules import successfully\n")
    return True

def test_model_creation():
    logger.info("Testing model creation...")
    
    try:
        from src.models.sleep_detection_model import create_sleep_detection_model
        
        model = create_sleep_detection_model()
        logger.info(f"  ✓ Model created with input shape {model.input_shape}")
        
        total_params = model.count_params()
        logger.info(f"  ✓ Total parameters: {total_params:,}")
        
        if 1000000 <= total_params <= 2000000:
            logger.info("  ✓ Parameter count within expected range (~1.2M)")
        else:
            logger.warning(f"  ! Parameter count {total_params:,} outside expected range")
        
        logger.info("✓ Model creation successful\n")
        return True
        
    except Exception as e:
        logger.error(f"  ✗ Model creation failed: {e}")
        return False

def check_dataset_folders():
    logger.info("Checking dataset folders...")
    
    awake_dir = Path('data/raw/awake')
    sleeping_dir = Path('data/raw/sleeping')
    
    has_awake = awake_dir.exists() and awake_dir.is_dir()
    has_sleeping = sleeping_dir.exists() and sleeping_dir.is_dir()
    
    if has_awake:
        awake_count = len(list(awake_dir.glob('*')))
        logger.info(f"  ✓ data/raw/awake/ ({awake_count} images)")
    else:
        logger.warning(f"  ! data/raw/awake/ - Not created yet")
    
    if has_sleeping:
        sleeping_count = len(list(sleeping_dir.glob('*')))
        logger.info(f"  ✓ data/raw/sleeping/ ({sleeping_count} images)")
    else:
        logger.warning(f"  ! data/raw/sleeping/ - Not created yet")
    
    if has_awake and has_sleeping:
        if awake_count > 0 and sleeping_count > 0:
            logger.info("✓ Dataset folders ready with images\n")
            return True
        else:
            logger.warning("! Dataset folders exist but are empty\n")
            return False
    else:
        logger.info("! Create dataset folders and add images before training\n")
        return False

def main():
    logger.info("="*60)
    logger.info("Sleep Detection System - Verification Check")
    logger.info("="*60 + "\n")
    
    results = {}
    
    results['dependencies'] = check_dependencies()
    results['structure'] = check_project_structure()
    results['source'] = check_source_files()
    results['docs'] = check_documentation()
    results['imports'] = test_imports()
    results['model'] = test_model_creation()
    results['dataset'] = check_dataset_folders()
    
    logger.info("="*60)
    logger.info("VERIFICATION SUMMARY")
    logger.info("="*60 + "\n")
    
    for check, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{check.upper():<20} {status}")
    
    logger.info("")
    
    critical_passes = all([
        results['dependencies'],
        results['structure'],
        results['source'],
        results['imports'],
        results['model']
    ])
    
    if critical_passes:
        logger.info("✓ Core system is ready!")
        
        if not results['dataset']:
            logger.info("")
            logger.info("NEXT STEPS:")
            logger.info("1. Create dataset folders:")
            logger.info("   mkdir -p data/raw/awake data/raw/sleeping")
            logger.info("2. Add face images to each folder")
            logger.info("3. Run: python scripts/validate_dataset.py --data-dir data/raw")
            logger.info("4. Train: python scripts/train.py --data-dir data/raw")
        else:
            logger.info("")
            logger.info("READY TO TRAIN:")
            logger.info("Run: python scripts/train.py --data-dir data/raw")
        
        return 0
    else:
        logger.error("✗ System has issues that need to be fixed")
        logger.error("Review the errors above and address them")
        return 1

if __name__ == '__main__':
    sys.exit(main())
