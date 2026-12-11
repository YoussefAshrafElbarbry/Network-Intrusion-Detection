# Random Forest Model Development Summary

## 1. Overview

Random Forest was implemented as the classical machine learning baseline for the Network Intrusion Detection project.

The primary objectives were to:

- Detect normal and malicious network traffic.
- Identify specific attack categories.
- Establish reliable baseline results for comparison with Artificial Neural Networks (ANN).
- Investigate class imbalance and model generalization.
- Develop reusable training and evaluation components.

ANN remains the primary model for further development.

## 2. Dataset and Training Configuration

| Parameter | Value |
|---|---:|
| Dataset | UNSW-NB15 |
| Original training records | 175,341 |
| Training partition | 140,273 |
| Validation partition | 35,068 |
| Selected input features | 41 |
| Encoded input features | 193 |
| Binary classes | 2 |
| Multi-class categories | 10 |
| Random state | 42 |
| Shared training-validation feature groups | 0 |

All experiments used the same saved training-validation split and fitted Random Forest preprocessing pipeline.

The original testing dataset remains reserved for final evaluation.

## 3. Baseline Hyperparameters

| Hyperparameter | Value |
|---|---|
| n_estimators | 100 |
| max_depth | None |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| max_features | sqrt |
| bootstrap | True |
| n_jobs | -1 |
| random_state | 42 |

These settings were preserved as the original baseline configuration.

## 4. Experiment Design

| ID | Experiment | Class Weight |
|---|---|---|
| RF-01 | Binary Baseline | None |
| RF-02 | Multi-class Baseline | None |
| RF-03 | Binary Balanced | Balanced |
| RF-04 | Multi-class Balanced | Balanced |
| RF-05 | Multi-class Partial | Square root of balanced weights |
| RF-06 | Multi-class Regularized | Partial weights |

RF-06 additionally used:

- max_depth = 24
- min_samples_leaf = 2

The regularization parameters were applied as experiment-specific overrides without modifying the original baseline configuration.

## 5. Binary Classification Results

| Metric | RF-01 Baseline | RF-03 Balanced |
|---|---:|---:|
| Accuracy | 95.38% | 95.14% |
| Balanced Accuracy | 94.13% | 94.64% |
| Macro F1 | 94.63% | 94.43% |
| Attack Precision | 95.70% | 96.81% |
| Attack Recall | 97.60% | 96.02% |
| False Positive Rate | 9.35% | 6.74% |
| False Negative Rate | 2.40% | 3.98% |
| False Positives | 1,047 | 755 |
| False Negatives | 572 | 950 |

RF-01 was selected as the dedicated binary Random Forest reference because it achieved higher Macro F1 and attack recall.

RF-03 reduced false alarms but increased the number of missed attacks.

## 6. Multi-class Classification Results

| Metric | RF-02 | RF-04 | RF-05 | RF-06 |
|---|---:|---:|---:|---:|
| Accuracy | 82.83% | 77.31% | 80.93% | 80.66% |
| Macro Precision | 72.29% | 62.78% | 64.83% | 64.39% |
| Macro Recall | 54.35% | 64.61% | 61.79% | 63.60% |
| Macro F1 | 56.35% | 59.88% | 61.25% | 62.00% |
| Weighted F1 | 81.12% | 80.28% | 82.13% | 81.74% |

RF-06 achieved the highest validation Macro F1 among the evaluated multi-class Random Forest models.

The overall improvement from RF-02 to RF-06 was approximately 5.65 percentage points in Macro F1.

## 7. Class Imbalance Experiments

Three class weighting strategies were evaluated:

- No class weighting.
- Fully balanced class weighting.
- Partial class weighting.

Balanced class weights were calculated exclusively from the training partition.

Partial class weights were calculated using the square root of the balanced class weights, corresponding to alpha = 0.5.

Fully balanced weighting improved minority-class recall but introduced additional classification errors.

Partial weighting provided a better overall Macro F1 trade-off than fully balanced weighting in the evaluated experiments.

## 8. Per-Class Performance

F1 scores for the four multi-class experiments:

| Category | RF-02 | RF-04 | RF-05 | RF-06 |
|---|---:|---:|---:|---:|
| Normal | 0.9267 | 0.9077 | 0.9240 | 0.9137 |
| Analysis | 0.1842 | 0.1903 | 0.2130 | 0.2738 |
| Backdoor | 0.1733 | 0.1258 | 0.1496 | 0.1722 |
| DoS | 0.1873 | 0.3826 | 0.4641 | 0.4809 |
| Exploits | 0.7489 | 0.6629 | 0.6963 | 0.6861 |
| Fuzzers | 0.7341 | 0.7373 | 0.7460 | 0.7411 |
| Generic | 0.9888 | 0.9885 | 0.9887 | 0.9880 |
| Reconnaissance | 0.8285 | 0.8294 | 0.8292 | 0.8278 |
| Shellcode | 0.6561 | 0.7020 | 0.6814 | 0.6772 |
| Worms | 0.2069 | 0.4615 | 0.4324 | 0.4390 |

Substantial improvements were observed for DoS, Analysis, and Worms compared with the original baseline.

However, Analysis and Backdoor remain challenging categories.

Worms results must be interpreted cautiously because the validation partition contains only 26 examples of this category.

## 9. Regularization and Generalization

| Metric | RF-05 Partial | RF-06 Regularized |
|---|---:|---:|
| Training Macro F1 | 80.18% | 74.25% |
| Validation Macro F1 | 61.25% | 62.00% |
| Macro F1 Gap | 18.94 pp | 12.26 pp |
| Training Time | 123.05 s | 32.24 s |
| Model Size | 45.39 MB | 24.13 MB |

Regularization reduced the training-validation performance gap while slightly improving validation Macro F1.

The observed training time decreased by approximately 73.80%, and the serialized model size decreased by approximately 46.84%.

These results indicate improved generalization on the validation partition, although overfitting remains present.

Execution times are hardware- and workload-dependent and represent the observed experiment runs.

## 10. Binary Detection Across All Models

Multi-class predictions were converted into binary predictions by mapping Normal to 0 and all attack categories to 1.

| Model | Attack Recall | False Positives | False Negatives |
|---|---:|---:|---:|
| RF-01 | 97.60% | 1,047 | 572 |
| RF-02 | 97.11% | 934 | 689 |
| RF-03 | 96.02% | 755 | 950 |
| RF-04 | 99.36% | 1,765 | 153 |
| RF-05 | 98.19% | 1,213 | 431 |
| RF-06 | 99.15% | 1,609 | 202 |

RF-04 achieved the highest binary attack recall but also produced the highest number of false alarms.

RF-06 provides both binary attack detection and specific attack-category predictions.

Binary attack recall must not be confused with multi-class attack-category recall.

## 11. Selected Random Forest References

### Dedicated Binary Reference

- Experiment: RF-01 Binary Baseline
- Accuracy: 95.38%
- Macro F1: 94.63%
- Attack Recall: 97.60%
- Model: rf_binary_baseline.joblib

### Multi-class Reference

- Experiment: RF-06 Multi-class Regularized
- Accuracy: 80.66%
- Macro F1: 62.00%
- Macro Recall: 63.60%
- Derived Binary Attack Recall: 99.15%
- Model: rf_multiclass_regularized.joblib

These models were selected using validation results. Final deployment decisions will be made after ANN development and final model evaluation.

## 12. Saved Model Artifacts

All models were serialized using joblib.

| Model | Size |
|---|---:|
| rf_binary_baseline.joblib | 15.95 MB |
| rf_multiclass_baseline.joblib | 43.37 MB |
| rf_binary_balanced.joblib | 16.58 MB |
| rf_multiclass_balanced.joblib | 39.57 MB |
| rf_multiclass_partial.joblib | 45.39 MB |
| rf_multiclass_regularized.joblib | 24.13 MB |

Model directory: models/random_forest/

All six models passed serialization and prediction restoration checks.

## 13. Experiment Reports

Saved CSV reports:

- reports/random_forest/all_experiments.csv
- reports/random_forest/binary_detection_comparison.csv
- reports/random_forest/multiclass_per_class_results.csv

Saved comparison figures:

- reports/figures/random_forest/multiclass_comparison.png
- reports/figures/random_forest/binary_detection_errors.png

All report and figure verification checks passed.

## 14. Automated Testing

Testing framework: pytest

| Test Group | Passed |
|---|---:|
| Data Preprocessing | 19 |
| Random Forest and Evaluation | 13 |
| Total | 32 |
| Failed | 0 |
| Pass Rate | 100% |
| Execution Time | 8.91 seconds |

Tests cover model creation, class weighting, regularization, binary and multi-class training, probability prediction, classification metrics, invalid binary labels, classification reports, and model serialization.

## 15. Limitations

- Class imbalance remains a significant challenge.
- Different attack categories can have identical or highly similar feature patterns.
- Conflicting labels may limit achievable classification performance.
- Minority categories remain difficult to classify accurately.
- False alarms and missed attacks require further investigation.
- The training-validation split prevents exact shared feature groups, but overlap with the original testing dataset has not yet been assessed.
- Model selection has been based on validation data, not final test results.

## 16. Conclusion

The Random Forest development phase successfully established and evaluated six classical machine learning reference models.

Class weighting and tree regularization improved multi-class Macro F1 from 56.35% to 62.00%.

All trained models, experiment reports, comparison figures, and automated tests were successfully verified.

The Random Forest references are ready for comparison with the Artificial Neural Network models.

Random Forest Development Status: COMPLETED.

Next Phase: Artificial Neural Network (ANN) Development.