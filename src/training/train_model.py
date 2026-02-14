import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import logging
import json

from src.models.sleep_detection_model import create_sleep_detection_model
from src.training.callbacks import CallbacksManager, CustomMetricsLogger

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Handles model training with comprehensive monitoring and evaluation.
    """

    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 3),
        dropout_rate: float = 0.5,
        l2_reg: float = 0.001,
        learning_rate: float = 0.001,
        output_dir: str = "models"
    ):
        """
        Initialize the model trainer.

        Args:
            input_shape: Input tensor shape
            dropout_rate: Dropout rate for regularization
            l2_reg: L2 regularization factor
            learning_rate: Learning rate for optimizer
            output_dir: Directory for saving models and logs
        """
        self.input_shape = input_shape
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.learning_rate = learning_rate
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = None
        self.history = None
        self.callbacks_manager = None

    def build_model(self):
        """
        Build and compile the model.
        """
        logger.info("Building model...")
        self.model = create_sleep_detection_model(
            input_shape=self.input_shape,
            dropout_rate=self.dropout_rate,
            l2_reg=self.l2_reg,
            learning_rate=self.learning_rate
        )
        logger.info(f"Model built with {self.model.count_params():,} parameters")

    def setup_callbacks(
        self,
        checkpoint_dir: str = "checkpoints",
        tensorboard_dir: str = "tensorboard",
        early_stopping_patience: int = 10,
        reduce_lr_patience: int = 5
    ):
        """
        Setup training callbacks.

        Args:
            checkpoint_dir: Directory for checkpoints
            tensorboard_dir: Directory for TensorBoard logs
            early_stopping_patience: Patience for early stopping
            reduce_lr_patience: Patience for learning rate reduction
        """
        logger.info("Setting up callbacks...")
        self.callbacks_manager = CallbacksManager(
            checkpoint_dir=str(self.output_dir / checkpoint_dir),
            tensorboard_dir=str(self.output_dir / tensorboard_dir),
            early_stopping_patience=early_stopping_patience,
            reduce_lr_patience=reduce_lr_patience
        )

    def train(
        self,
        train_dataset: tf.data.Dataset,
        val_dataset: tf.data.Dataset,
        epochs: int = 100,
        batch_size: int = 32,
        class_weights: Optional[Dict[int, float]] = None,
        initial_epoch: int = 0,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model.

        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            epochs: Maximum number of epochs
            batch_size: Batch size for training
            class_weights: Dictionary mapping class indices to weights
            initial_epoch: Starting epoch (for resuming)
            verbose: Verbosity mode

        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        if self.callbacks_manager is None:
            self.setup_callbacks()

        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Training samples: {len(train_dataset) * batch_size}")
        logger.info(f"Validation samples: {len(val_dataset) * batch_size}")

        callbacks = self.callbacks_manager.get_all_callbacks()

        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            initial_epoch=initial_epoch,
            verbose=verbose
        )

        logger.info("Training completed")
        return self.history

    def evaluate(
        self,
        test_dataset: tf.data.Dataset,
        batch_size: int = 32
    ) -> Dict[str, float]:
        """
        Evaluate the model on test dataset.

        Args:
            test_dataset: Test dataset
            batch_size: Batch size for evaluation

        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")

        logger.info("Evaluating model on test dataset...")
        results = self.model.evaluate(test_dataset, verbose=1)

        metric_names = self.model.metrics_names
        metrics_dict = dict(zip(metric_names, results))

        logger.info("Test Results:")
        for name, value in metrics_dict.items():
            logger.info(f"  {name}: {value:.4f}")

        return metrics_dict

    def save_model(
        self,
        model_name: str = "final_model",
        save_format: str = "keras"
    ):
        """
        Save the trained model.

        Args:
            model_name: Name for the saved model
            save_format: Format to save ('keras', 'h5', 'tf')
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")

        filepath = self.output_dir / f"{model_name}.{save_format}"
        self.model.save(str(filepath), save_format=save_format)
        logger.info(f"Model saved to {filepath}")

    def save_training_info(self, training_info: Dict[str, Any]):
        """
        Save training information to JSON.

        Args:
            training_info: Dictionary with training information
        """
        info_path = self.output_dir / "training_info.json"
        with open(info_path, 'w') as f:
            json.dump(training_info, f, indent=2)
        logger.info(f"Training info saved to {info_path}")

    def get_best_epoch(self) -> int:
        """
        Get the epoch with best validation loss.

        Returns:
            Best epoch number (1-indexed)
        """
        if self.history is None:
            raise ValueError("Model not trained yet.")

        val_losses = self.history.history['val_loss']
        best_epoch = int(tf.argmin(val_losses).numpy()) + 1
        logger.info(f"Best epoch: {best_epoch} with val_loss: {min(val_losses):.4f}")
        return best_epoch

    def detect_overfitting(self, threshold: float = 0.1) -> Dict[str, Any]:
        """
        Detect if overfitting occurred during training.

        Args:
            threshold: Gap threshold for overfitting detection

        Returns:
            Dictionary with overfitting information
        """
        if self.history is None:
            raise ValueError("Model not trained yet.")

        train_losses = self.history.history['loss']
        val_losses = self.history.history['val_loss']

        final_train_loss = train_losses[-1]
        final_val_loss = val_losses[-1]
        gap = final_train_loss - final_val_loss

        overfitting_detected = gap > threshold
        best_val_loss = min(val_losses)
        best_epoch = int(tf.argmin(val_losses).numpy()) + 1

        overfitting_info = {
            'overfitting_detected': overfitting_detected,
            'final_train_loss': float(final_train_loss),
            'final_val_loss': float(final_val_loss),
            'loss_gap': float(gap),
            'best_val_loss': float(best_val_loss),
            'best_epoch': best_epoch,
            'threshold': threshold
        }

        if overfitting_detected:
            logger.warning(
                f"Overfitting detected: Train Loss={final_train_loss:.4f}, "
                f"Val Loss={final_val_loss:.4f}, Gap={gap:.4f}"
            )
        else:
            logger.info("No significant overfitting detected")

        return overfitting_info

    def get_training_metrics(self) -> Dict[str, Any]:
        """
        Get comprehensive training metrics.

        Returns:
            Dictionary with training metrics
        """
        if self.history is None:
            raise ValueError("Model not trained yet.")

        train_losses = self.history.history['loss']
        val_losses = self.history.history['val_loss']
        train_accs = self.history.history['accuracy']
        val_accs = self.history.history['val_accuracy']

        metrics = {
            'total_epochs': len(train_losses),
            'final_train_loss': float(train_losses[-1]),
            'final_val_loss': float(val_losses[-1]),
            'final_train_accuracy': float(train_accs[-1]),
            'final_val_accuracy': float(val_accs[-1]),
            'best_train_loss': float(min(train_losses)),
            'best_val_loss': float(min(val_losses)),
            'best_train_accuracy': float(max(train_accs)),
            'best_val_accuracy': float(max(val_accs)),
            'loss_gap': float(train_losses[-1] - val_losses[-1]),
            'accuracy_gap': float(train_accs[-1] - val_accs[-1])
        }

        return metrics


def train_model(
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    test_dataset: Optional[tf.data.Dataset] = None,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.5,
    l2_reg: float = 0.001,
    class_weights: Optional[Dict[int, float]] = None,
    output_dir: str = "models",
    model_name: str = "sleep_detection_model"
) -> Tuple[keras.Model, keras.callbacks.History, Dict[str, Any]]:
    """
    Convenience function to train a model end-to-end.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset (optional)
        epochs: Maximum number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        dropout_rate: Dropout rate
        l2_reg: L2 regularization factor
        class_weights: Class weights for imbalance
        output_dir: Output directory
        model_name: Model name for saving

    Returns:
        Tuple of (model, history, training_metrics)
    """
    trainer = ModelTrainer(
        input_shape=(128, 128, 3),
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
        output_dir=output_dir
    )

    trainer.build_model()
    trainer.setup_callbacks()

    history = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=epochs,
        batch_size=batch_size,
        class_weights=class_weights
    )

    overfitting_info = trainer.detect_overfitting()
    training_metrics = trainer.get_training_metrics()

    trainer.save_model(model_name=model_name)

    if test_dataset is not None:
        test_metrics = trainer.evaluate(test_dataset, batch_size=batch_size)
        training_metrics['test_metrics'] = test_metrics

    training_info = {
        'model_name': model_name,
        'hyperparameters': {
            'learning_rate': learning_rate,
            'dropout_rate': dropout_rate,
            'l2_reg': l2_reg,
            'batch_size': batch_size,
            'epochs': epochs
        },
        'overfitting_info': overfitting_info,
        'training_metrics': training_metrics
    }

    trainer.save_training_info(training_info)

    return trainer.model, history, training_metrics


if __name__ == '__main__':
    logger.info("Model training module loaded successfully")
