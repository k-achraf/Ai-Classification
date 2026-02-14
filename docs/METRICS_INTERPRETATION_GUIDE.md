# Sleep Detection Model - Metrics Interpretation Guide

This guide explains how to interpret the evaluation metrics for the sleep detection model, designed for both technical and non-technical stakeholders.

## Overview

The sleep detection model is a binary classifier that predicts whether a person is **Awake** or **Sleeping** based on webcam images. Understanding the metrics helps assess model performance and make informed decisions about deployment.

---

## Key Performance Metrics

### 1. Accuracy

**Definition**: The proportion of all predictions that are correct.

**Formula**: `(True Positives + True Negatives) / Total Predictions`

**Interpretation**:
- **95%+**: Excellent - The model is highly reliable overall
- **90-95%**: Good - The model performs well for most cases
- **80-90%**: Fair - The model has room for improvement
- **< 80%**: Poor - Significant issues with model performance

**Important Note**: Accuracy can be misleading when classes are imbalanced. For example, if 90% of samples are "Awake", a model that always predicts "Awake" would have 90% accuracy but would fail to detect sleeping.

---

### 2. Precision (Positive Predictive Value)

**Definition**: When the model predicts "Sleeping", how often is it correct?

**Formula**: `True Positives / (True Positives + False Positives)`

**Business Impact**:
- **High precision** means fewer false alarms (the model rarely says someone is sleeping when they're actually awake)
- **Low precision** means many false alarms (the model frequently incorrectly reports sleeping)

**When Precision Matters**:
- If false alarms cause significant disruption (e.g., waking up a user unnecessarily)
- When user trust is critical
- In systems where false positives have high costs

**Interpretation**:
- **90%+**: Excellent - Very few false alarms
- **80-90%**: Good - Acceptable false alarm rate
- **70-80%**: Fair - May cause occasional annoyances
- **< 70%**: Poor - Too many false alarms

---

### 3. Recall (Sensitivity, True Positive Rate)

**Definition**: Of all actual sleeping instances, how many does the model detect?

**Formula**: `True Positives / (True Positives + False Negatives)`

**Business Impact**:
- **High recall** means the model rarely misses when someone is sleeping
- **Low recall** means the model fails to detect many sleeping instances

**When Recall Matters**:
- In safety-critical applications (e.g., detecting driver drowsiness)
- When missing a sleeping person has serious consequences
- For monitoring applications where detection is the primary goal

**Interpretation**:
- **90%+**: Excellent - Catches almost all sleeping instances
- **80-90%**: Good - Detects most sleeping instances
- **70-80%**: Fair - Misses some sleeping instances
- **< 70%**: Poor - Fails to detect many sleeping instances

---

### 4. F1-Score

**Definition**: The harmonic mean of precision and recall, balancing both metrics.

**Formula**: `2 × (Precision × Recall) / (Precision + Recall)`

**Business Impact**:
- Provides a single metric that balances false positives and false negatives
- Useful when you need to optimize for both types of errors

**Interpretation**:
- **90%+**: Excellent balance
- **80-90%**: Good balance
- **70-80%**: Fair - May need adjustment for your use case
- **< 70%**: Poor - Significant performance issues

---

### 5. Specificity (True Negative Rate)

**Definition**: When a person is awake, how often does the model correctly predict "Awake"?

**Formula**: `True Negatives / (True Negatives + False Positives)`

**Business Impact**:
- **High specificity** means the model correctly identifies awake people most of the time
- **Low specificity** means the model frequently mistakes awake people for sleeping

**Interpretation**:
- **90%+**: Excellent - Very rarely mistakes awake for sleeping
- **80-90%**: Good - Generally reliable for awake detection
- **70-80%**: Fair - Some confusion with awake states
- **< 70%**: Poor - Frequent misclassification of awake states

---

## Advanced Metrics

### ROC Curve and AUC

**Definition**: The Receiver Operating Characteristic (ROC) curve plots the True Positive Rate (Recall) against the False Positive Rate (1 - Specificity) at various threshold settings.

**AUC (Area Under Curve)**: A single number summarizing the ROC curve.

**Interpretation**:
- **0.9-1.0**: Excellent - The model has strong discriminatory power
- **0.8-0.9**: Good - The model performs well
- **0.7-0.8**: Fair - Acceptable performance
- **0.5-0.7**: Poor - The model struggles to distinguish classes
- **0.5**: Random guessing - The model provides no value
- **< 0.5**: Worse than random - The model is making systematic errors

**Optimal Threshold**: The point on the ROC curve that maximizes the difference between TPR and FPR. This may differ from the default 0.5 threshold.

---

### Precision-Recall Curve

**Definition**: Plots precision against recall at various threshold settings.

**Average Precision (AP)**: The area under the precision-recall curve.

**When to Use**:
- More informative than ROC when classes are imbalanced
- Focuses on the positive class (sleeping detection)

**Interpretation**:
- **0.9-1.0**: Excellent - Maintains high precision across recall levels
- **0.8-0.9**: Good - Generally reliable precision-recall tradeoff
- **0.7-0.8**: Fair - Some degradation at higher recall
- **< 0.7**: Poor - Precision drops significantly with increased recall

---

### Confusion Matrix

**Definition**: A table that shows the breakdown of predictions versus actual labels.

```
                Predicted
              Awake   Sleeping
Actual
Awake         TN       FP
Sleeping      FN       TP
```

**Key Components**:
- **True Negatives (TN)**: Correctly identified as awake
- **False Positives (FP)**: Incorrectly identified as sleeping (false alarm)
- **False Negatives (FN)**: Incorrectly identified as awake (missed detection)
- **True Positives (TP)**: Correctly identified as sleeping

**Interpretation**:
- Focus on the values in the off-diagonal cells (FP and FN)
- Compare FP and FN to determine which error type is more common
- Use the normalized confusion matrix to see error rates

---

## Error Analysis

### False Positive Rate (FPR)

**Definition**: The proportion of awake instances incorrectly classified as sleeping.

**Formula**: `False Positives / (True Negatives + False Positives)`

**Interpretation**:
- **< 5%**: Excellent - Very few false alarms
- **5-10%**: Good - Acceptable false alarm rate
- **10-20%**: Fair - May cause occasional annoyance
- **> 20%**: Poor - Too many false alarms

---

### False Negative Rate (FNR)

**Definition**: The proportion of sleeping instances incorrectly classified as awake.

**Formula**: `False Negatives / (False Negatives + True Positives)`

**Interpretation**:
- **< 5%**: Excellent - Very few missed detections
- **5-10%**: Good - Most sleeping instances detected
- **10-20%**: Fair - Some missed detections
- **> 20%**: Poor - Many missed detections

---

## Choosing the Right Threshold

The default classification threshold is **0.5**, meaning predictions ≥ 0.5 are classified as "Sleeping". However, you can adjust this threshold based on your use case.

### When to Increase the Threshold (> 0.5)
- **Goal**: Reduce false alarms (improve precision)
- **Trade-off**: May miss some sleeping instances (lower recall)
- **Use Case**: When false alarms are more costly than missed detections

### When to Decrease the Threshold (< 0.5)
- **Goal**: Catch more sleeping instances (improve recall)
- **Trade-off**: May increase false alarms (lower precision)
- **Use Case**: When missing sleeping is more costly than false alarms

### Finding the Optimal Threshold
1. Review the threshold analysis plot
2. Identify the threshold that maximizes your key metric (F1, recall, or precision)
3. Consider your specific business requirements
4. Test the chosen threshold on real-world data

---

## Use Case Examples

### Example 1: Driver Drowsiness Detection
**Priority**: Safety - Must detect sleeping
**Key Metrics**: Recall > 95%, F1-Score > 85%
**Threshold**: Lower threshold (e.g., 0.3) to maximize recall
**Acceptable Trade-off**: More false alarms to ensure no missed detections

### Example 2: Smart Home Automation
**Priority**: Convenience - Balance accuracy and reliability
**Key Metrics**: Accuracy > 90%, Precision > 85%
**Threshold**: Standard threshold (0.5) or slightly higher
**Acceptable Trade-off**: Balanced approach

### Example 3: Sleep Quality Monitoring
**Priority**: Accuracy - Precise measurement
**Key Metrics**: Accuracy > 95%, Specificity > 90%
**Threshold**: Higher threshold (e.g., 0.7) to reduce false alarms
**Acceptable Trade-off**: Fewer false alarms, even if it means missing some sleeping instances

---

## Improving Model Performance

### If Precision is Low (Too Many False Alarms)
- Collect more diverse awake-state data
- Improve data quality and labeling
- Adjust classification threshold upward
- Consider data augmentation for awake states
- Review false positive cases for patterns

### If Recall is Low (Too Many Missed Detections)
- Collect more diverse sleeping-state data
- Include edge cases (different sleeping positions, lighting)
- Adjust classification threshold downward
- Consider data augmentation for sleeping states
- Review false negative cases for patterns

### If Overall Performance is Poor
- Increase dataset size and diversity
- Review data quality and labeling consistency
- Consider model architecture improvements
- Check for data leakage or overfitting
- Review training hyperparameters

---

## Common Pitfalls

### 1. Relying Solely on Accuracy
- Accuracy can be misleading with imbalanced datasets
- Always review precision, recall, and F1-score

### 2. Ignoring the Confusion Matrix
- The confusion matrix reveals error patterns
- Helps identify which classes the model struggles with

### 3. Using the Wrong Threshold
- Default threshold (0.5) may not be optimal
- Choose threshold based on your use case requirements

### 4. Overfitting to Test Data
- Avoid repeatedly tuning on the same test set
- Use separate validation and test sets

### 5. Ignoring Real-World Performance
- Lab performance may not match real-world performance
- Monitor performance after deployment

---

## Summary Checklist

Before deploying the model, ensure:

- [ ] Accuracy is acceptable for your use case
- [ ] Precision meets your false alarm tolerance
- [ ] Recall meets your detection requirements
- [ ] F1-Score shows good balance
- [ ] AUC indicates strong discriminatory power
- [ ] Confusion matrix shows acceptable error rates
- [ ] Classification threshold is optimized for your use case
- [ ] Model has been tested on diverse real-world scenarios
- [ ] Performance metrics are consistent across different conditions
- [ ] You have a plan for monitoring and updating the model

---

## Contact & Support

For questions about model evaluation or performance interpretation, refer to:
- [ARCHITECTURE.md](../ARCHITECTURE.md) - System architecture overview
- [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) - Model design details
- [DATA_COLLECTION_GUIDELINES.md](DATA_COLLECTION_GUIDELINES.md) - Data quality requirements

---

*Last Updated: 2026-02-14*
