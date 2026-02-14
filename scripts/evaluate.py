import argparse
import logging
import tensorflow as tf
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset_loader import DatasetLoader
from src.models.sleep_detection_model import SleepDetectionCNN
from src.evaluation import ModelEvaluator, EvaluationVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Evaluate sleep detection model')
    
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to saved model file (.h5 or SavedModel)')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Path to test data directory')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold (default: 0.5)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for evaluation (default: 32)')
    parser.add_argument('--image-size', type=int, nargs=2, default=[128, 128],
                       help='Image size (height width, default: 128 128)')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip generating plots')
    parser.add_argument('--class-names', type=str, nargs=2, 
                       default=['Awake', 'Sleeping'],
                       help='Class names (default: Awake Sleeping)')

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("Sleep Detection Model Evaluation")
    logger.info("="*60)
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Classification threshold: {args.threshold}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Image size: {args.image_size}")
    logger.info("="*60)

    try:
        logger.info("Loading model...")
        model = tf.keras.models.load_model(args.model_path)
        logger.info("Model loaded successfully")
        logger.info(f"Model summary:")
        model.summary(print_fn=logger.info)

        logger.info("\nLoading test dataset...")
        loader = DatasetLoader(
            data_dir=args.data_dir,
            image_size=tuple(args.image_size)
        )
        
        test_dataset = loader.load_dataset(
            batch_size=args.batch_size,
            shuffle=False
        )
        
        num_samples = len(list(test_dataset.unbatch()))
        logger.info(f"Test dataset loaded: {num_samples} samples")

        logger.info("\nInitializing evaluator...")
        evaluator = ModelEvaluator(
            model=model,
            output_dir=args.output_dir,
            threshold=args.threshold
        )

        logger.info("Running full evaluation...")
        report = evaluator.evaluate_full(test_dataset)

        logger.info("\n" + "="*60)
        logger.info("EVALUATION RESULTS")
        logger.info("="*60)
        
        logger.info(f"\nTotal Samples: {report['evaluation_config']['total_samples']}")
        logger.info(f"Classification Threshold: {report['evaluation_config']['threshold']}")
        
        logger.info("\nBasic Metrics:")
        for metric, value in report['basic_metrics'].items():
            logger.info(f"  {metric}: {value:.4f}")

        logger.info("\nROC Analysis:")
        logger.info(f"  AUC: {report['roc_metrics']['auc']:.4f}")
        logger.info(f"  Optimal Threshold: {report['roc_metrics']['optimal_threshold']:.4f}")

        logger.info("\nPrecision-Recall Analysis:")
        logger.info(f"  Average Precision: {report['precision_recall_metrics']['average_precision']:.4f}")
        logger.info(f"  Optimal F1: {report['precision_recall_metrics']['optimal_f1']:.4f}")

        logger.info("\nConfusion Matrix:")
        cm = report['false_positive_analysis']['confusion_matrix']
        logger.info(f"  True Negatives: {cm['true_negatives']}")
        logger.info(f"  False Positives: {cm['false_positives']}")
        logger.info(f"  False Negatives: {cm['false_negatives']}")
        logger.info(f"  True Positives: {cm['true_positives']}")

        logger.info("\nError Rates:")
        logger.info(f"  False Positive Rate: {report['false_positive_analysis']['false_positive_rate']:.4f}")
        logger.info(f"  False Negative Rate: {report['false_positive_analysis']['false_negative_rate']:.4f}")

        logger.info("\nClassification Report:")
        logger.info(f"\n{report['classification_report']}")

        if not args.no_plots:
            logger.info("\nGenerating visualizations...")
            visualizer = EvaluationVisualizer(
                output_dir=Path(args.output_dir) / 'plots'
            )

            visualizer.plot_confusion_matrix(
                evaluator.y_true,
                evaluator.y_pred,
                class_names=args.class_names,
                save_path='confusion_matrix.png'
            )
            logger.info("  Confusion matrix plot saved")

            visualizer.plot_confusion_matrix(
                evaluator.y_true,
                evaluator.y_pred,
                class_names=args.class_names,
                normalize=True,
                save_path='confusion_matrix_normalized.png'
            )
            logger.info("  Normalized confusion matrix plot saved")

            roc_metrics = evaluator.compute_roc_metrics()
            visualizer.plot_roc_curve(
                roc_metrics['fpr'],
                roc_metrics['tpr'],
                roc_metrics['auc'],
                save_path='roc_curve.png',
                optimal_point=(roc_metrics['optimal_fpr'], roc_metrics['optimal_tpr'])
            )
            logger.info("  ROC curve plot saved")

            pr_metrics = evaluator.compute_precision_recall_metrics()
            visualizer.plot_precision_recall_curve(
                pr_metrics['precision'],
                pr_metrics['recall'],
                pr_metrics['average_precision'],
                save_path='precision_recall_curve.png',
                optimal_point=(pr_metrics['optimal_recall'], pr_metrics['optimal_precision'])
            )
            logger.info("  Precision-Recall curve plot saved")

            visualizer.plot_metrics_comparison(
                report['basic_metrics'],
                save_path='metrics_comparison.png'
            )
            logger.info("  Metrics comparison plot saved")

            threshold_df = evaluator.analyze_threshold_performance()
            visualizer.plot_threshold_analysis(
                threshold_df,
                save_path='threshold_analysis.png'
            )
            logger.info("  Threshold analysis plot saved")

            fp_analysis = report['false_positive_analysis']
            fp_confidences = fp_analysis.get('fp_prediction_confidence', [])
            fn_confidences = fp_analysis.get('fn_prediction_confidence', [])
            visualizer.plot_error_distribution(
                fp_confidences,
                fn_confidences,
                save_path='error_distribution.png'
            )
            logger.info("  Error distribution plot saved")

            visualizer.plot_evaluation_summary(
                evaluator.y_true,
                evaluator.y_pred,
                evaluator.y_pred_proba,
                report['basic_metrics'],
                roc_metrics,
                pr_metrics,
                save_path='evaluation_summary.png'
            )
            logger.info("  Evaluation summary plot saved")

        logger.info("\n" + "="*60)
        logger.info("EVALUATION COMPLETED SUCCESSFULLY")
        logger.info("="*60)
        logger.info(f"\nResults saved to: {args.output_dir}")

        if not args.no_plots:
            logger.info(f"Plots saved to: {Path(args.output_dir) / 'plots'}")

        logger.info("\nNext Steps:")
        logger.info("  1. Review the evaluation report in evaluation_results/evaluation_report.json")
        logger.info("  2. Examine the confusion matrix to identify error patterns")
        logger.info("  3. Check ROC and PR curves to assess model performance")
        logger.info("  4. Analyze error cases to guide data collection improvements")
        logger.info("  5. Refer to docs/METRICS_INTERPRETATION_GUIDE.md for metric explanations")
        logger.info("  6. See docs/ERROR_CASE_ANALYSIS.md for improvement recommendations")

    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == '__main__':
    main()
