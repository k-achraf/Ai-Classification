import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CallbacksManager:
    """
    Manages Keras callbacks for training with best practices.
    """

    def __init__(
        self,
        checkpoint_dir: str = "models/checkpoints",
        tensorboard_dir: str = "logs/tensorboard",
        early_stopping_patience: int = 10,
        reduce_lr_patience: int = 5,
        reduce_lr_factor: float = 0.5,
        min_lr: float = 1e-7,
        monitor: str = "val_loss"
    ):
        """
        Initialize the callbacks manager.

        Args:
            checkpoint_dir: Directory for model checkpoints
            tensorboard_dir: Directory for TensorBoard logs
            early_stopping_patience: Epochs to wait before early stopping
            reduce_lr_patience: Epochs to wait before reducing LR
            reduce_lr_factor: Factor to reduce learning rate by
            min_lr: Minimum learning rate
            monitor: Metric to monitor for callbacks
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.tensorboard_dir = Path(tensorboard_dir)
        self.early_stopping_patience = early_stopping_patience
        self.reduce_lr_patience = reduce_lr_patience
        self.reduce_lr_factor = reduce_lr_factor
        self.min_lr = min_lr
        self.monitor = monitor

        self._create_directories()

    def _create_directories(self):
        """Create necessary directories if they don't exist."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directories: {self.checkpoint_dir}, {self.tensorboard_dir}")

    def get_early_stopping(self) -> keras.callbacks.EarlyStopping:
        """
        Create EarlyStopping callback.

        Returns:
            EarlyStopping callback instance
        """
        return keras.callbacks.EarlyStopping(
            monitor=self.monitor,
            patience=self.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
            mode='min'
        )

    def get_model_checkpoint(
        self,
        model_name: str = "best_model",
        save_best_only: bool = True,
        save_weights_only: bool = False
    ) -> keras.callbacks.ModelCheckpoint:
        """
        Create ModelCheckpoint callback.

        Args:
            model_name: Name of the model file
            save_best_only: Save only the best model
            save_weights_only: Save only weights (not full model)

        Returns:
            ModelCheckpoint callback instance
        """
        filepath = self.checkpoint_dir / f"{model_name}.keras"
        return keras.callbacks.ModelCheckpoint(
            filepath=str(filepath),
            monitor=self.monitor,
            save_best_only=save_best_only,
            save_weights_only=save_weights_only,
            mode='min',
            verbose=1
        )

    def get_tensorboard(self) -> keras.callbacks.TensorBoard:
        """
        Create TensorBoard callback.

        Returns:
            TensorBoard callback instance
        """
        return keras.callbacks.TensorBoard(
            log_dir=str(self.tensorboard_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch',
            profile_batch='500,520'
        )

    def get_reduce_lr_on_plateau(self) -> keras.callbacks.ReduceLROnPlateau:
        """
        Create ReduceLROnPlateau callback.

        Returns:
            ReduceLROnPlateau callback instance
        """
        return keras.callbacks.ReduceLROnPlateau(
            monitor=self.monitor,
            factor=self.reduce_lr_factor,
            patience=self.reduce_lr_patience,
            min_lr=self.min_lr,
            verbose=1,
            mode='min',
            cooldown=0
        )

    def get_csv_logger(
        self,
        csv_filename: str = "training_log.csv"
    ) -> keras.callbacks.CSVLogger:
        """
        Create CSVLogger callback.

        Args:
            csv_filename: Name of the CSV log file

        Returns:
            CSVLogger callback instance
        """
        filepath = self.checkpoint_dir.parent / csv_filename
        return keras.callbacks.CSVLogger(str(filepath), append=True)

    def get_custom_metrics_logger(self) -> "CustomMetricsLogger":
        """
        Create custom metrics logger callback.

        Returns:
            CustomMetricsLogger callback instance
        """
        return CustomMetricsLogger()

    def get_all_callbacks(
        self,
        model_name: str = "best_model",
        use_csv_logger: bool = True,
        use_custom_logger: bool = True
    ) -> List[keras.callbacks.Callback]:
        """
        Get all configured callbacks.

        Args:
            model_name: Name for model checkpoint
            use_csv_logger: Whether to include CSV logger
            use_custom_logger: Whether to include custom metrics logger

        Returns:
            List of configured callbacks
        """
        callbacks = [
            self.get_early_stopping(),
            self.get_model_checkpoint(model_name=model_name),
            self.get_tensorboard(),
            self.get_reduce_lr_on_plateau()
        ]

        if use_csv_logger:
            callbacks.append(self.get_csv_logger())

        if use_custom_logger:
            callbacks.append(self.get_custom_metrics_logger())

        logger.info(f"Configured {len(callbacks)} callbacks")
        return callbacks


class CustomMetricsLogger(keras.callbacks.Callback):
    """
    Custom callback to log additional metrics and detect overfitting.
    """

    def __init__(self, overfitting_threshold: float = 0.1):
        """
        Initialize custom metrics logger.

        Args:
            overfitting_threshold: Threshold for overfitting detection
        """
        super().__init__()
        self.overfitting_threshold = overfitting_threshold
        self.best_val_loss = float('inf')
        self.overfitting_detected = False
        self.overfitting_epoch = None

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        """
        Called at the end of each epoch.

        Args:
            epoch: Current epoch number
            logs: Dictionary of metrics
        """
        logs = logs or {}
        train_loss = logs.get('loss')
        val_loss = logs.get('val_loss')

        if train_loss is not None and val_loss is not None:
            gap = train_loss - val_loss

            if gap > self.overfitting_threshold and not self.overfitting_detected:
                self.overfitting_detected = True
                self.overfitting_epoch = epoch
                logger.warning(
                    f"Overfitting detected at epoch {epoch + 1}: "
                    f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                    f"Gap={gap:.4f}"
                )

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

    def get_overfitting_info(self) -> Dict[str, Any]:
        """
        Get overfitting detection information.

        Returns:
            Dictionary with overfitting information
        """
        return {
            'overfitting_detected': self.overfitting_detected,
            'overfitting_epoch': self.overfitting_epoch,
            'best_val_loss': self.best_val_loss
        }


class LearningRateScheduler(keras.callbacks.Callback):
    """
    Custom learning rate scheduler with warmup and cosine decay.
    """

    def __init__(
        self,
        warmup_epochs: int = 5,
        total_epochs: int = 100,
        initial_lr: float = 1e-4,
        peak_lr: float = 1e-3
    ):
        """
        Initialize learning rate scheduler.

        Args:
            warmup_epochs: Number of warmup epochs
            total_epochs: Total training epochs
            initial_lr: Initial learning rate
            peak_lr: Peak learning rate after warmup
        """
        super().__init__()
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.initial_lr = initial_lr
        self.peak_lr = peak_lr

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None):
        """
        Adjust learning rate at the beginning of each epoch.

        Args:
            epoch: Current epoch number
            logs: Dictionary of metrics (unused)
        """
        if epoch < self.warmup_epochs:
            lr = self.initial_lr + (self.peak_lr - self.initial_lr) * epoch / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.peak_lr * 0.5 * (1 + tf.math.cos(tf.constant(progress * 3.14159)))

        keras.backend.set_value(self.model.optimizer.learning_rate, lr)
        logger.info(f"Epoch {epoch + 1}: Learning rate = {lr:.6f}")


if __name__ == '__main__':
    manager = CallbacksManager()
    callbacks = manager.get_all_callbacks()
    print(f"Configured {len(callbacks)} callbacks:")
    for i, callback in enumerate(callbacks, 1):
        print(f"{i}. {callback.__class__.__name__}")
