import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Optional, Dict, Any, List
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingVisualizer:
    """
    Visualizes training progress and model performance.
    """

    def __init__(self, output_dir: str = "plots"):
        """
        Initialize the visualizer.

        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)

    def plot_training_curves(
        self,
        history: Any,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot training and validation loss/accuracy curves.

        Args:
            history: Training history object
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        epochs = range(1, len(history.history['loss']) + 1)

        axes[0, 0].plot(epochs, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
        axes[0, 0].plot(epochs, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Loss Curves', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)

        best_val_loss_idx = int(np.argmin(history.history['val_loss']))
        best_val_loss = history.history['val_loss'][best_val_loss_idx]
        axes[0, 0].scatter(
            [best_val_loss_idx + 1],
            [best_val_loss],
            color='green',
            s=100,
            zorder=5,
            label=f'Best Val Loss: {best_val_loss:.4f}'
        )
        axes[0, 0].legend(fontsize=10)

        axes[0, 1].plot(epochs, history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        axes[0, 1].plot(epochs, history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_title('Accuracy Curves', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('Accuracy', fontsize=12)
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0, 1])

        if 'precision' in history.history:
            axes[1, 0].plot(epochs, history.history['precision'], 'b-', label='Training Precision', linewidth=2)
            axes[1, 0].plot(epochs, history.history['val_precision'], 'r-', label='Validation Precision', linewidth=2)
            axes[1, 0].set_title('Precision Curves', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Epoch', fontsize=12)
            axes[1, 0].set_ylabel('Precision', fontsize=12)
            axes[1, 0].legend(fontsize=10)
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_ylim([0, 1])
        else:
            axes[1, 0].text(0.5, 0.5, 'Precision metrics not available', 
                          ha='center', va='center', transform=axes[1, 0].transAxes, fontsize=12)

        if 'recall' in history.history:
            axes[1, 1].plot(epochs, history.history['recall'], 'b-', label='Training Recall', linewidth=2)
            axes[1, 1].plot(epochs, history.history['val_recall'], 'r-', label='Validation Recall', linewidth=2)
            axes[1, 1].set_title('Recall Curves', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch', fontsize=12)
            axes[1, 1].set_ylabel('Recall', fontsize=12)
            axes[1, 1].legend(fontsize=10)
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_ylim([0, 1])
        else:
            axes[1, 1].text(0.5, 0.5, 'Recall metrics not available', 
                          ha='center', va='center', transform=axes[1, 1].transAxes, fontsize=12)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Training curves saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_loss_gap(
        self,
        history: Any,
        save_path: Optional[str] = None,
        show: bool = False,
        threshold: float = 0.1
    ):
        """
        Plot the gap between training and validation loss.

        Args:
            history: Training history object
            save_path: Path to save the plot
            show: Whether to display the plot
            threshold: Overfitting threshold line
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        epochs = range(1, len(history.history['loss']) + 1)
        loss_gap = np.array(history.history['loss']) - np.array(history.history['val_loss'])

        ax.plot(epochs, loss_gap, 'b-', linewidth=2, label='Loss Gap (Train - Val)')
        ax.axhline(y=threshold, color='r', linestyle='--', linewidth=2, 
                  label=f'Overfitting Threshold ({threshold})')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)

        overfitting_epochs = epochs[loss_gap > threshold]
        if len(overfitting_epochs) > 0:
            ax.fill_between(epochs, loss_gap, threshold, where=(loss_gap > threshold), 
                          color='red', alpha=0.3, label='Overfitting Region')

        ax.set_title('Training vs Validation Loss Gap', fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss Gap', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Loss gap plot saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = ['Awake', 'Sleeping'],
        save_path: Optional[str] = None,
        show: bool = False,
        normalize: bool = False
    ):
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of the classes
            save_path: Path to save the plot
            show: Whether to display the plot
            normalize: Whether to normalize the confusion matrix
        """
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot ROC curve.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        from sklearn.metrics import roc_curve, auc

        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.plot(fpr, tpr, color='darkorange', linewidth=2, 
               label=f'ROC Curve (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle='--', 
               label='Random Classifier (AUC = 0.5)')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('Receiver Operating Characteristic (ROC) Curve', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot Precision-Recall curve.

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        from sklearn.metrics import precision_recall_curve, average_precision_score

        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.plot(recall, precision, color='blue', linewidth=2, 
               label=f'PR Curve (AP = {avg_precision:.4f})')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_training_summary(
        self,
        history: Any,
        training_metrics: Dict[str, Any],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot comprehensive training summary.

        Args:
            history: Training history object
            training_metrics: Dictionary of training metrics
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3)

        epochs = range(1, len(history.history['loss']) + 1)

        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(epochs, history.history['loss'], 'b-', label='Training', linewidth=2)
        ax1.plot(epochs, history.history['val_loss'], 'r-', label='Validation', linewidth=2)
        ax1.set_title('Loss Over Time', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        best_val_loss_idx = int(np.argmin(history.history['val_loss']))
        ax1.axvline(x=best_val_loss_idx + 1, color='green', linestyle='--', 
                   alpha=0.5, label=f'Best Epoch: {best_val_loss_idx + 1}')
        ax1.legend()

        ax2 = fig.add_subplot(gs[0, 2])
        ax2.plot(epochs, history.history['accuracy'], 'b-', label='Training', linewidth=2)
        ax2.plot(epochs, history.history['val_accuracy'], 'r-', label='Validation', linewidth=2)
        ax2.set_title('Accuracy Over Time', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim([0, 1])
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[1, :])
        loss_gap = np.array(history.history['loss']) - np.array(history.history['val_loss'])
        ax3.plot(epochs, loss_gap, 'b-', linewidth=2, label='Loss Gap')
        ax3.axhline(y=0.1, color='r', linestyle='--', label='Overfitting Threshold')
        ax3.fill_between(epochs, loss_gap, 0.1, where=(loss_gap > 0.1), 
                         color='red', alpha=0.3)
        ax3.set_title('Training vs Validation Loss Gap', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss Gap')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        metrics_text = f"""
        Training Summary
        {'='*50}

        Total Epochs: {len(epochs)}

        Final Metrics:
        - Train Loss: {training_metrics['final_train_loss']:.4f}
        - Val Loss: {training_metrics['final_val_loss']:.4f}
        - Train Acc: {training_metrics['final_train_accuracy']:.4f}
        - Val Acc: {training_metrics['final_val_accuracy']:.4f}

        Best Metrics:
        - Best Train Loss: {training_metrics['best_train_loss']:.4f}
        - Best Val Loss: {training_metrics['best_val_loss']:.4f}
        - Best Train Acc: {training_metrics['best_train_accuracy']:.4f}
        - Best Val Acc: {training_metrics['best_val_accuracy']:.4f}

        Gaps:
        - Loss Gap: {training_metrics['loss_gap']:.4f}
        - Accuracy Gap: {training_metrics['accuracy_gap']:.4f}
        """

        ax4 = fig.add_subplot(gs[2, :])
        ax4.text(0.5, 0.5, metrics_text, ha='center', va='center',
                fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax4.axis('off')

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Training summary saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def create_performance_report(
        self,
        model: Any,
        test_dataset: Any,
        history: Any,
        training_metrics: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create comprehensive performance report.

        Args:
            model: Trained model
            test_dataset: Test dataset
            history: Training history
            training_metrics: Training metrics dictionary
            save_path: Path to save the report

        Returns:
            Dictionary with performance metrics
        """
        y_true = []
        y_pred = []
        y_pred_proba = []

        for images, labels in test_dataset:
            predictions = model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred.extend((predictions > 0.5).astype(int).flatten())
            y_pred_proba.extend(predictions.flatten())

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_pred_proba = np.array(y_pred_proba)

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, confusion_matrix
        )

        performance = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc_roc': roc_auc_score(y_true, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }

        self.plot_confusion_matrix(y_true, y_pred, 
                                  save_path=save_path.replace('.png', '_cm.png') if save_path else None)
        self.plot_roc_curve(y_true, y_pred_proba,
                           save_path=save_path.replace('.png', '_roc.png') if save_path else None)
        self.plot_precision_recall_curve(y_true, y_pred_proba,
                                        save_path=save_path.replace('.png', '_pr.png') if save_path else None)

        if save_path:
            report_path = Path(save_path).parent / 'performance_report.json'
            import json
            with open(report_path, 'w') as f:
                json.dump(performance, f, indent=2)
            logger.info(f"Performance report saved to {report_path}")

        return performance


if __name__ == '__main__':
    logger.info("Visualization module loaded successfully")
