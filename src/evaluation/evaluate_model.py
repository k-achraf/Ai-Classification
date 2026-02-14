import tensorflow as tf
import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import logging
import json
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    classification_report
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for sleep detection.
    """

    def __init__(
        self,
        model: tf.keras.Model,
        output_dir: str = "evaluation_results",
        threshold: float = 0.5
    ):
        """
        Initialize the model evaluator.

        Args:
            model: Trained Keras model
            output_dir: Directory to save evaluation results
            threshold: Classification threshold for binary predictions
        """
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = threshold
        self.y_true = None
        self.y_pred = None
        self.y_pred_proba = None

    def collect_predictions(
        self,
        dataset: tf.data.Dataset
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Collect predictions from dataset.

        Args:
            dataset: Test dataset

        Returns:
            Tuple of (y_true, y_pred, y_pred_proba)
        """
        logger.info("Collecting predictions...")

        y_true = []
        y_pred = []
        y_pred_proba = []

        for images, labels in dataset:
            predictions = self.model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred_proba.extend(predictions.flatten())
            y_pred.extend((predictions > self.threshold).astype(int).flatten())

        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.y_pred_proba = np.array(y_pred_proba)

        logger.info(f"Collected {len(self.y_true)} predictions")
        return self.y_true, self.y_pred, self.y_pred_proba

    def compute_confusion_matrix(
        self,
        normalize: bool = False
    ) -> np.ndarray:
        """
        Compute confusion matrix.

        Args:
            normalize: Whether to normalize the confusion matrix

        Returns:
            Confusion matrix
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        cm = confusion_matrix(self.y_true, self.y_pred)

        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        return cm

    def compute_basic_metrics(self) -> Dict[str, float]:
        """
        Compute basic classification metrics.

        Returns:
            Dictionary of metrics
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        metrics = {
            'accuracy': accuracy_score(self.y_true, self.y_pred),
            'precision': precision_score(self.y_true, self.y_pred, zero_division=0),
            'recall': recall_score(self.y_true, self.y_pred, zero_division=0),
            'f1_score': f1_score(self.y_true, self.y_pred, zero_division=0),
            'specificity': self._compute_specificity(),
            'sensitivity': recall_score(self.y_true, self.y_pred, zero_division=0)
        }

        return metrics

    def _compute_specificity(self) -> float:
        """
        Compute specificity (true negative rate).

        Returns:
            Specificity score
        """
        cm = self.compute_confusion_matrix()
        tn = cm[0, 0]
        fp = cm[0, 1]
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0

    def compute_roc_metrics(self) -> Dict[str, Any]:
        """
        Compute ROC curve and AUC metrics.

        Returns:
            Dictionary with ROC metrics
        """
        if self.y_true is None or self.y_pred_proba is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        fpr, tpr, thresholds = roc_curve(self.y_true, self.y_pred_proba)
        roc_auc = auc(fpr, tpr)

        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]

        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'auc': roc_auc,
            'optimal_threshold': optimal_threshold,
            'optimal_fpr': fpr[optimal_idx],
            'optimal_tpr': tpr[optimal_idx]
        }

    def compute_precision_recall_metrics(self) -> Dict[str, Any]:
        """
        Compute precision-recall curve metrics.

        Returns:
            Dictionary with PR metrics
        """
        if self.y_true is None or self.y_pred_proba is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        precision, recall, thresholds = precision_recall_curve(
            self.y_true, self.y_pred_proba
        )
        avg_precision = average_precision_score(self.y_true, self.y_pred_proba)

        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

        return {
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds,
            'average_precision': avg_precision,
            'optimal_threshold': optimal_threshold,
            'optimal_precision': precision[optimal_idx],
            'optimal_recall': recall[optimal_idx],
            'optimal_f1': f1_scores[optimal_idx]
        }

    def analyze_false_positives(
        self,
        dataset: tf.data.Dataset
    ) -> Dict[str, Any]:
        """
        Analyze false positive cases.

        Args:
            dataset: Test dataset

        Returns:
            Dictionary with false positive analysis
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        fp_indices = np.where((self.y_true == 0) & (self.y_pred == 1))[0]
        fn_indices = np.where((self.y_true == 1) & (self.y_pred == 0))[0]

        cm = self.compute_confusion_matrix()
        tn, fp, fn, tp = cm.ravel()

        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        fp_analysis = {
            'total_false_positives': len(fp_indices),
            'total_false_negatives': len(fn_indices),
            'false_positive_rate': false_positive_rate,
            'false_negative_rate': false_negative_rate,
            'confusion_matrix': {
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_positives': int(tp)
            },
            'fp_prediction_confidence': [],
            'fn_prediction_confidence': []
        }

        if len(fp_indices) > 0:
            fp_analysis['fp_prediction_confidence'] = [
                float(self.y_pred_proba[idx]) for idx in fp_indices[:10]
            ]

        if len(fn_indices) > 0:
            fn_analysis['fn_prediction_confidence'] = [
                float(self.y_pred_proba[idx]) for idx in fn_indices[:10]
            ]

        return fp_analysis

    def analyze_threshold_performance(
        self,
        thresholds: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        Analyze performance across different thresholds.

        Args:
            thresholds: Array of thresholds to evaluate

        Returns:
            DataFrame with performance metrics per threshold
        """
        if self.y_true is None or self.y_pred_proba is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        if thresholds is None:
            thresholds = np.arange(0.1, 1.0, 0.05)

        results = []
        for threshold in thresholds:
            y_pred_thresh = (self.y_pred_proba >= threshold).astype(int)
            results.append({
                'threshold': threshold,
                'accuracy': accuracy_score(self.y_true, y_pred_thresh),
                'precision': precision_score(self.y_true, y_pred_thresh, zero_division=0),
                'recall': recall_score(self.y_true, y_pred_thresh, zero_division=0),
                'f1_score': f1_score(self.y_true, y_pred_thresh, zero_division=0)
            })

        return pd.DataFrame(results)

    def generate_classification_report(self) -> str:
        """
        Generate detailed classification report.

        Returns:
            Classification report string
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        target_names = ['Awake', 'Sleeping']
        return classification_report(self.y_true, self.y_pred, target_names=target_names)

    def save_evaluation_report(self, report: Dict[str, Any]):
        """
        Save evaluation report to JSON.

        Args:
            report: Evaluation report dictionary
        """
        report_path = self.output_dir / 'evaluation_report.json'
        
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            return obj

        serializable_report = {
            k: convert_to_serializable(v) for k, v in report.items()
        }

        with open(report_path, 'w') as f:
            json.dump(serializable_report, f, indent=2)

        logger.info(f"Evaluation report saved to {report_path}")

    def evaluate_full(
        self,
        dataset: tf.data.Dataset
    ) -> Dict[str, Any]:
        """
        Perform full evaluation.

        Args:
            dataset: Test dataset

        Returns:
            Complete evaluation report
        """
        logger.info("Starting full evaluation...")

        self.collect_predictions(dataset)

        basic_metrics = self.compute_basic_metrics()
        roc_metrics = self.compute_roc_metrics()
        pr_metrics = self.compute_precision_recall_metrics()
        fp_analysis = self.analyze_false_positives(dataset)
        threshold_df = self.analyze_threshold_performance()

        report = {
            'model_summary': {
                'total_parameters': self.model.count_params(),
                'input_shape': self.model.input_shape,
                'output_shape': self.model.output_shape
            },
            'evaluation_config': {
                'threshold': self.threshold,
                'total_samples': len(self.y_true)
            },
            'basic_metrics': basic_metrics,
            'roc_metrics': {
                'auc': float(roc_metrics['auc']),
                'optimal_threshold': float(roc_metrics['optimal_threshold'])
            },
            'precision_recall_metrics': {
                'average_precision': float(pr_metrics['average_precision']),
                'optimal_threshold': float(pr_metrics['optimal_threshold']),
                'optimal_f1': float(pr_metrics['optimal_f1'])
            },
            'false_positive_analysis': fp_analysis,
            'threshold_performance': threshold_df.to_dict('records'),
            'classification_report': self.generate_classification_report()
        }

        self.save_evaluation_report(report)

        logger.info("Full evaluation completed")
        return report

    def get_error_cases(
        self,
        dataset: tf.data.Dataset,
        max_cases: int = 20
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get detailed error cases for analysis.

        Args:
            dataset: Test dataset
            max_cases: Maximum number of error cases to return

        Returns:
            Dictionary with false positive and false negative cases
        """
        if self.y_true is None or self.y_pred is None:
            raise ValueError("Predictions not collected. Call collect_predictions() first.")

        fp_indices = np.where((self.y_true == 0) & (self.y_pred == 1))[0]
        fn_indices = np.where((self.y_true == 1) & (self.y_pred == 0))[0]

        error_cases = {
            'false_positives': [],
            'false_negatives': []
        }

        idx = 0
        for images, labels in dataset:
            batch_size = images.shape[0]
            for i in range(batch_size):
                global_idx = idx + i
                if global_idx in fp_indices:
                    error_cases['false_positives'].append({
                        'index': int(global_idx),
                        'true_label': int(self.y_true[global_idx]),
                        'predicted_label': int(self.y_pred[global_idx]),
                        'confidence': float(self.y_pred_proba[global_idx])
                    })
                elif global_idx in fn_indices:
                    error_cases['false_negatives'].append({
                        'index': int(global_idx),
                        'true_label': int(self.y_true[global_idx]),
                        'predicted_label': int(self.y_pred[global_idx]),
                        'confidence': float(self.y_pred_proba[global_idx])
                    })

                if (len(error_cases['false_positives']) >= max_cases and 
                    len(error_cases['false_negatives']) >= max_cases):
                    break

            idx += batch_size
            if (len(error_cases['false_positives']) >= max_cases and 
                len(error_cases['false_negatives']) >= max_cases):
                break

        return error_cases


def evaluate_model(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    output_dir: str = "evaluation_results",
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Convenience function to evaluate a model.

    Args:
        model: Trained Keras model
        dataset: Test dataset
        output_dir: Output directory for results
        threshold: Classification threshold

    Returns:
        Evaluation report
    """
    evaluator = ModelEvaluator(
        model=model,
        output_dir=output_dir,
        threshold=threshold
    )

    return evaluator.evaluate_full(dataset)


if __name__ == '__main__':
    logger.info("Model evaluation module loaded successfully")
