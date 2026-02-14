import tensorflow as tf
import logging
import argparse
from pathlib import Path

from src.data.dataset_loader import DatasetLoader
from src.data.data_augmentation import DataAugmentation
from src.training.train_model import ModelTrainer, train_model
from src.training.visualization import TrainingVisualizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train Sleep Detection CNN Model')
    parser.add_argument('--data_dir', type=str, default='data/dataset',
                       help='Path to dataset directory')
    parser.add_argument('--image_size', type=int, nargs=2, default=[128, 128],
                       help='Image size (height width)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Maximum number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--dropout_rate', type=float, default=0.5,
                       help='Dropout rate')
    parser.add_argument('--l2_reg', type=float, default=0.001,
                       help='L2 regularization factor')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='Training data split ratio')
    parser.add_argument('--output_dir', type=str, default='models',
                       help='Output directory for models and logs')
    parser.add_argument('--use_augmentation', action='store_true',
                       help='Use data augmentation')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='Patience for early stopping')
    parser.add_argument('--reduce_lr_patience', type=int, default=5,
                       help='Patience for learning rate reduction')
    parser.add_argument('--model_name', type=str, default='sleep_detection_model',
                       help='Model name for saving')
    
    args = parser.parse_args()

    logger.info("="*80)
    logger.info("Sleep Detection CNN Training")
    logger.info("="*80)

    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Image size: {args.image_size}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Dropout rate: {args.dropout_rate}")
    logger.info(f"L2 regularization: {args.l2_reg}")
    logger.info(f"Use augmentation: {args.use_augmentation}")
    logger.info(f"Output directory: {args.output_dir}")

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return

    logger.info("Loading datasets...")
    loader = DatasetLoader(
        data_dir=str(data_dir),
        image_size=tuple(args.image_size),
        batch_size=args.batch_size
    )

    train_paths, val_paths, test_paths = loader.load_image_paths()
    logger.info(f"Train samples: {len(train_paths)}")
    logger.info(f"Val samples: {len(val_paths)}")
    logger.info(f"Test samples: {len(test_paths)}")

    class_weights = loader.calculate_class_weights(train_paths)
    logger.info(f"Class weights: {class_weights}")

    augmentation = DataAugmentation() if args.use_augmentation else None

    train_dataset = loader.create_dataset(
        train_paths,
        shuffle=True,
        augmentation=augmentation,
        prefetch=True
    )

    val_dataset = loader.create_dataset(
        val_paths,
        shuffle=False,
        augmentation=None,
        prefetch=True
    )

    test_dataset = loader.create_dataset(
        test_paths,
        shuffle=False,
        augmentation=None,
        prefetch=True
    )

    logger.info("Initializing trainer...")
    trainer = ModelTrainer(
        input_shape=tuple(args.image_size) + (3,),
        dropout_rate=args.dropout_rate,
        l2_reg=args.l2_reg,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir
    )

    trainer.build_model()

    trainer.setup_callbacks(
        checkpoint_dir="checkpoints",
        tensorboard_dir="tensorboard",
        early_stopping_patience=args.early_stopping_patience,
        reduce_lr_patience=args.reduce_lr_patience
    )

    logger.info("Starting training...")
    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weights=class_weights
    )

    logger.info("Training completed. Evaluating model...")
    test_metrics = trainer.evaluate(test_dataset, batch_size=args.batch_size)

    logger.info("Analyzing training...")
    overfitting_info = trainer.detect_overfitting()
    training_metrics = trainer.get_training_metrics()

    logger.info("Saving model...")
    trainer.save_model(model_name=args.model_name)

    logger.info("Creating visualizations...")
    visualizer = TrainingVisualizer(output_dir=Path(args.output_dir) / 'plots')

    visualizer.plot_training_curves(
        history,
        save_path='training_curves.png'
    )

    visualizer.plot_loss_gap(
        history,
        save_path='loss_gap.png',
        threshold=0.1
    )

    visualizer.plot_training_summary(
        history,
        training_metrics,
        save_path='training_summary.png'
    )

    logger.info("Creating performance report...")
    performance = visualizer.create_performance_report(
        model=trainer.model,
        test_dataset=test_dataset,
        history=history,
        training_metrics=training_metrics,
        save_path=str(Path(args.output_dir) / 'plots' / 'performance_report.json')
    )

    training_info = {
        'model_name': args.model_name,
        'hyperparameters': {
            'learning_rate': args.learning_rate,
            'dropout_rate': args.dropout_rate,
            'l2_reg': args.l2_reg,
            'batch_size': args.batch_size,
            'epochs': len(history.history['loss']),
            'image_size': args.image_size,
            'use_augmentation': args.use_augmentation
        },
        'data_splits': {
            'train_samples': len(train_paths),
            'val_samples': len(val_paths),
            'test_samples': len(test_paths)
        },
        'class_weights': class_weights,
        'overfitting_info': overfitting_info,
        'training_metrics': training_metrics,
        'test_metrics': test_metrics,
        'performance_metrics': performance
    }

    trainer.save_training_info(training_info)

    logger.info("="*80)
    logger.info("Training Summary")
    logger.info("="*80)
    logger.info(f"Total Epochs: {len(history.history['loss'])}")
    logger.info(f"Best Epoch: {trainer.get_best_epoch()}")
    logger.info(f"Final Train Loss: {training_metrics['final_train_loss']:.4f}")
    logger.info(f"Final Val Loss: {training_metrics['final_val_loss']:.4f}")
    logger.info(f"Final Train Acc: {training_metrics['final_train_accuracy']:.4f}")
    logger.info(f"Final Val Acc: {training_metrics['final_val_accuracy']:.4f}")
    logger.info(f"Test Accuracy: {test_metrics.get('accuracy', 'N/A'):.4f}")
    logger.info(f"Test Precision: {test_metrics.get('precision', 'N/A'):.4f}")
    logger.info(f"Test Recall: {test_metrics.get('recall', 'N/A'):.4f}")
    logger.info(f"Test AUC: {test_metrics.get('auc', 'N/A'):.4f}")
    logger.info(f"Overfitting Detected: {overfitting_info['overfitting_detected']}")
    logger.info("="*80)

    logger.info(f"All results saved to: {args.output_dir}")
    logger.info("Training completed successfully!")


if __name__ == '__main__':
    main()
