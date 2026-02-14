import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Optional, Dict, Any, List
from pathlib import Path
import logging
from sklearn.metrics import confusion_matrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EvaluationVisualizer:
    """
    Visualizes evaluation metrics and results.
    """

    def __init__(self, output_dir: str = "evaluation_results/plots"):
        """
        Initialize the evaluation visualizer.

        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = ['Awake', 'Sleeping'],
        normalize: bool = False,
        save_path: Optional[str] = None,
        show: bool = False,
        title: str = "Confusion Matrix"
    ):
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names of the classes
            normalize: Whether to normalize the confusion matrix
            save_path: Path to save the plot
            show: Whether to display the plot
            title: Plot title
        """
        cm = confusion_matrix(y_true, y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = f"Normalized {title}"
            cmap = 'Blues'
        else:
            fmt = 'd'
            cmap = 'YlOrRd'

        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
            linewidths=0.5,
            linecolor='gray'
        )

        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Predicted Label', fontsize=14)
        ax.set_ylabel('True Label', fontsize=14)

        tn, fp, fn, tp = cm.ravel() if not normalize else None
        if not normalize:
            stats_text = (
                f'True Negatives: {tn}\n'
                f'False Positives: {fp}\n'
                f'False Negatives: {fn}\n'
                f'True Positives: {tp}'
            )
            plt.text(1.6, 0.5, stats_text, fontsize=11, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                    transform=ax.transAxes)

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
        fpr: np.ndarray,
        tpr: np.ndarray,
        auc_score: float,
        save_path: Optional[str] = None,
        show: bool = False,
        optimal_point: Optional[tuple] = None
    ):
        """
        Plot ROC curve.

        Args:
            fpr: False positive rates
            tpr: True positive rates
            auc_score: AUC score
            save_path: Path to save the plot
            show: Whether to display the plot
            optimal_point: Optimal threshold point (fpr, tpr)
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        ax.plot(fpr, tpr, color='darkorange', linewidth=2, 
               label=f'ROC Curve (AUC = {auc_score:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle='--', 
               label='Random Classifier (AUC = 0.5)')

        if optimal_point:
            ax.scatter(optimal_point[0], optimal_point[1], 
                      color='red', s=100, zorder=5,
                      label=f'Optimal Threshold\n(TPR={optimal_point[1]:.3f}, FPR={optimal_point[0]:.3f})')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=14)
        ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=14)
        ax.set_title('Receiver Operating Characteristic (ROC) Curve', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)

        ax.fill_between(fpr, tpr, alpha=0.3, color='orange')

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
        precision: np.ndarray,
        recall: np.ndarray,
        avg_precision: float,
        save_path: Optional[str] = None,
        show: bool = False,
        optimal_point: Optional[tuple] = None
    ):
        """
        Plot Precision-Recall curve.

        Args:
            precision: Precision values
            recall: Recall values
            avg_precision: Average precision score
            save_path: Path to save the plot
            show: Whether to display the plot
            optimal_point: Optimal threshold point (precision, recall)
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        ax.plot(recall, precision, color='blue', linewidth=2, 
               label=f'PR Curve (AP = {avg_precision:.4f})')

        if optimal_point:
            ax.scatter(optimal_point[0], optimal_point[1], 
                      color='red', s=100, zorder=5,
                      label=f'Optimal Threshold\n(Precision={optimal_point[1]:.3f}, Recall={optimal_point[0]:.3f})')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall (Sensitivity)', fontsize=14)
        ax.set_ylabel('Precision', fontsize=14)
        ax.set_title('Precision-Recall Curve', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='lower left', fontsize=11)
        ax.grid(True, alpha=0.3)

        ax.fill_between(recall, precision, alpha=0.3, color='blue')

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-Recall curve saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_metrics_comparison(
        self,
        metrics: Dict[str, float],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot comparison of key metrics.

        Args:
            metrics: Dictionary of metric names and values
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
        metric_values = [
            metrics.get('accuracy', 0),
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0),
            metrics.get('specificity', 0)
        ]

        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

        ax.set_ylim([0, 1.0])
        ax.set_ylabel('Score', fontsize=14)
        ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)
        ax.grid(axis='y', alpha=0.3)

        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_threshold_analysis(
        self,
        threshold_df,
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot performance across different thresholds.

        Args:
            threshold_df: DataFrame with threshold performance data
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        thresholds = threshold_df['threshold'].values

        axes[0, 0].plot(thresholds, threshold_df['accuracy'], 'b-', linewidth=2, label='Accuracy')
        axes[0, 0].axhline(y=threshold_df['accuracy'].max(), color='r', linestyle='--', alpha=0.5,
                          label=f'Max: {threshold_df["accuracy"].max():.3f}')
        axes[0, 0].set_xlabel('Threshold', fontsize=12)
        axes[0, 0].set_ylabel('Accuracy', fontsize=12)
        axes[0, 0].set_title('Accuracy vs Threshold', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(thresholds, threshold_df['precision'], 'g-', linewidth=2, label='Precision')
        axes[0, 1].plot(thresholds, threshold_df['recall'], 'r-', linewidth=2, label='Recall')
        axes[0, 1].axvline(x=0.5, color='k', linestyle='--', alpha=0.5, label='Default Threshold')
        axes[0, 1].set_xlabel('Threshold', fontsize=12)
        axes[0, 1].set_ylabel('Score', fontsize=12)
        axes[0, 1].set_title('Precision & Recall vs Threshold', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(thresholds, threshold_df['f1_score'], 'purple', linewidth=2, label='F1-Score')
        optimal_threshold = threshold_df.loc[threshold_df['f1_score'].idxmax(), 'threshold']
        axes[1, 0].axvline(x=optimal_threshold, color='r', linestyle='--', alpha=0.5,
                          label=f'Optimal: {optimal_threshold:.2f}')
        axes[1, 0].set_xlabel('Threshold', fontsize=12)
        axes[1, 0].set_ylabel('F1-Score', fontsize=12)
        axes[1, 0].set_title('F1-Score vs Threshold', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(thresholds, threshold_df['precision'], 'g-', linewidth=2, label='Precision')
        axes[1, 1].plot(thresholds, threshold_df['recall'], 'r-', linewidth=2, label='Recall')
        axes[1, 1].plot(thresholds, threshold_df['f1_score'], 'purple', linewidth=2, label='F1-Score')
        axes[1, 1].axvline(x=optimal_threshold, color='k', linestyle='--', alpha=0.5, label='Optimal Threshold')
        axes[1, 1].set_xlabel('Threshold', fontsize=12)
        axes[1, 1].set_ylabel('Score', fontsize=12)
        axes[1, 1].set_title('Combined Metrics vs Threshold', fontsize=14, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Threshold analysis saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_error_distribution(
        self,
        fp_confidences: List[float],
        fn_confidences: List[float],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Plot distribution of prediction confidences for errors.

        Args:
            fp_confidences: Confidence scores for false positives
            fn_confidences: Confidence scores for false negatives
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        if fp_confidences:
            axes[0].hist(fp_confidences, bins=20, color='red', alpha=0.7, edgecolor='black')
            axes[0].axvline(x=np.mean(fp_confidences), color='darkred', linestyle='--', linewidth=2,
                           label=f'Mean: {np.mean(fp_confidences):.3f}')
            axes[0].set_xlabel('Prediction Confidence (Sleeping)', fontsize=12)
            axes[0].set_ylabel('Count', fontsize=12)
            axes[0].set_title(f'False Positive Distribution (n={len(fp_confidences)})', 
                             fontsize=14, fontweight='bold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        else:
            axes[0].text(0.5, 0.5, 'No False Positives', ha='center', va='center',
                        transform=axes[0].transAxes, fontsize=14)

        if fn_confidences:
            axes[1].hist(fn_confidences, bins=20, color='orange', alpha=0.7, edgecolor='black')
            axes[1].axvline(x=np.mean(fn_confidences), color='darkorange', linestyle='--', linewidth=2,
                           label=f'Mean: {np.mean(fn_confidences):.3f}')
            axes[1].set_xlabel('Prediction Confidence (Sleeping)', fontsize=12)
            axes[1].set_ylabel('Count', fontsize=12)
            axes[1].set_title(f'False Negative Distribution (n={len(fn_confidences)})', 
                             fontsize=14, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'No False Negatives', ha='center', va='center',
                        transform=axes[1].transAxes, fontsize=14)

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Error distribution saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_evaluation_summary(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
        metrics: Dict[str, float],
        roc_metrics: Dict[str, Any],
        pr_metrics: Dict[str, Any],
        save_path: Optional[str] = None,
        show: bool = False
    ):
        """
        Create comprehensive evaluation summary dashboard.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            metrics: Basic metrics dictionary
            roc_metrics: ROC metrics dictionary
            pr_metrics: PR metrics dictionary
            save_path: Path to save the plot
            show: Whether to display the plot
        """
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(3, 3)

        ax1 = fig.add_subplot(gs[0, 0])
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=['Awake', 'Sleeping'], yticklabels=['Awake', 'Sleeping'])
        ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('True')

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(roc_metrics['fpr'], roc_metrics['tpr'], 'b-', linewidth=2,
                label=f'ROC (AUC = {roc_metrics["auc"]:.4f})')
        ax2.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random')
        ax2.scatter([roc_metrics['optimal_fpr']], [roc_metrics['optimal_tpr']], 
                   color='red', s=100, zorder=5)
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curve', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(pr_metrics['recall'], pr_metrics['precision'], 'g-', linewidth=2,
                label=f'PR (AP = {pr_metrics["average_precision"]:.4f})')
        ax3.scatter([pr_metrics['optimal_recall']], [pr_metrics['optimal_precision']], 
                   color='red', s=100, zorder=5)
        ax3.set_xlabel('Recall')
        ax3.set_ylabel('Precision')
        ax3.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'Specificity']
        metric_values = [
            metrics.get('accuracy', 0),
            metrics.get('precision', 0),
            metrics.get('recall', 0),
            metrics.get('f1_score', 0),
            metrics.get('specificity', 0)
        ]
        colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c', '#f39c12']

        ax4 = fig.add_subplot(gs[1, :2])
        bars = ax4.bar(metric_names, metric_values, color=colors, alpha=0.8, edgecolor='black')
        ax4.set_ylim([0, 1])
        ax4.set_ylabel('Score')
        ax4.set_title('Performance Metrics', fontsize=14, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)
        for bar, value in zip(bars, metric_values):
            ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        ax5 = fig.add_subplot(gs[1, 2])
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax5,
                   xticklabels=['Awake', 'Sleeping'], yticklabels=['Awake', 'Sleeping'])
        ax5.set_title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
        ax5.set_xlabel('Predicted')
        ax5.set_ylabel('True')

        summary_text = f"""
        EVALUATION SUMMARY
        {'='*50}

        Total Samples: {len(y_true)}

        Performance Metrics:
        - Accuracy: {metrics['accuracy']:.4f}
        - Precision: {metrics['precision']:.4f}
        - Recall: {metrics['recall']:.4f}
        - F1-Score: {metrics['f1_score']:.4f}
        - Specificity: {metrics['specificity']:.4f}

        ROC Analysis:
        - AUC: {roc_metrics['auc']:.4f}
        - Optimal Threshold: {roc_metrics['optimal_threshold']:.4f}

        PR Analysis:
        - Average Precision: {pr_metrics['average_precision']:.4f}
        - Optimal Threshold: {pr_metrics['optimal_threshold']:.4f}

        Confusion Matrix:
        - True Negatives: {cm[0, 0]}
        - False Positives: {cm[0, 1]}
        - False Negatives: {cm[1, 0]}
        - True Positives: {cm[1, 1]}

        Error Rates:
        - False Positive Rate: {cm[0, 1] / (cm[0, 0] + cm[0, 1]):.4f}
        - False Negative Rate: {cm[1, 0] / (cm[1, 0] + cm[1, 1]):.4f}
        """

        ax6 = fig.add_subplot(gs[2, :])
        ax6.text(0.5, 0.5, summary_text, ha='center', va='center',
                fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax6.axis('off')

        plt.tight_layout()

        if save_path:
            filepath = self.output_dir / save_path if '/' not in save_path else Path(save_path)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            logger.info(f"Evaluation summary saved to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()


if __name__ == '__main__':
    logger.info("Evaluation visualization module loaded successfully")
