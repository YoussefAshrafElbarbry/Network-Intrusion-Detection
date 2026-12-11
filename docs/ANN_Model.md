# Artificial Neural Network (ANN)

## 1. Overview

The Artificial Neural Network (ANN) is developed as a network intrusion detection and attack classification model using the UNSW-NB15 dataset.

The model supports two complementary tasks:

- Binary intrusion detection: distinguishing normal network traffic from attacks.
- Multiclass classification: identifying normal traffic and nine attack categories.

The ANN is evaluated alongside the Random Forest reference model using consistent experimental conditions.

## 2. Dataset and Preprocessing

| Parameter | Value |
|---|---:|
| Original training dataset | 175,341 records |
| Training records | 140,273 |
| Original validation records | 35,068 |
| Excluded overlapping encoded validation records | 424 |
| Final validation records | 34,644 |
| Raw input features | 41 |
| Encoded input features | 193 |
| Output classes | 10 |

The preprocessing pipeline includes:

- Feature selection.
- Log transformation of selected numerical features.
- Numerical feature standardization.
- One-hot encoding of categorical features.
- Group-based training and validation splitting.
- Encoded feature overlap detection.
- Training-only preprocessing fitting.

The official test dataset remains untouched during model development, configuration selection, and threshold optimization.

## 3. Experimental Methodology

The following experiments were conducted:

- Binary and multiclass baseline ANN models.
- Standard and log-transformed preprocessing comparisons.
- Balanced and partial class weighting.
- Macro F1-based checkpoint selection.
- Class weight strength optimization.
- Dropout and L2 regularization.
- Neural network architecture optimization.
- Duplicate and conflicting-record removal experiments.
- Feature ablation experiments.
- Binary detection threshold optimization.
- Multi-seed stability analysis.
- Final model configuration selection.

Validation Macro F1 was used as the primary multiclass model selection metric because of the substantial class imbalance in the dataset.

## 4. Random Seed Stability Analysis

Two final ANN configurations were evaluated using five random seeds: 42, 7, 21, 123, and 2026.

| Metric | ANN-07A Reference | ANN-10C TCP Sequence |
|---|---:|---:|
| Mean accuracy | 0.801357 | 0.802679 |
| Mean Macro F1 | 0.587762 | 0.585987 |
| Macro F1 standard deviation | 0.010725 | 0.013266 |
| Mean Macro Recall | 0.615247 | 0.608505 |
| Encoded input features | 193 | 191 |
| Winning seeds | 3/5 | 2/5 |

ANN-07A was selected because it achieved a slightly higher mean Macro F1 and lower Macro F1 variability.

The observed difference is small and does not establish statistically conclusive superiority.

Random seed 42 was retained for consistency and reproducibility rather than selecting the highest-performing individual seed.

## 5. Final ANN Architecture

| Parameter | Selected Configuration |
|---|---|
| Model | ANN-07A Reference |
| Input features | 193 |
| Hidden layers | 128, 64, 32 |
| Hidden activation | ReLU |
| Dropout rate | 0.10 |
| L2 regularization | 0.0 |
| Output neurons | 10 |
| Output activation | Softmax |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Batch size | 256 |
| Maximum epochs | 50 |
| Early stopping patience | 7 |
| Checkpoint monitor | Validation Macro F1 |
| Class weighting | Partial class weighting |
| Class weight alpha | 0.35 |
| Random seed | 42 |
| Best epoch | 46 |
| Trainable parameters | 35,498 |
| Model file size | Approximately 0.442 MiB |

## 6. Attack Categories

The model predicts the following classes:

| Class ID | Category |
|---:|---|
| 0 | Normal |
| 1 | Analysis |
| 2 | Backdoor |
| 3 | DoS |
| 4 | Exploits |
| 5 | Fuzzers |
| 6 | Generic |
| 7 | Reconnaissance |
| 8 | Shellcode |
| 9 | Worms |

## 7. Multiclass Validation Results

| Metric | Result |
|---|---:|
| Accuracy | 80.3833% |
| Balanced accuracy | 63.2242% |
| Macro Precision | 61.0875% |
| Macro Recall | 63.2242% |
| Macro F1 | 59.3246% |
| Weighted F1 | 80.7634% |

Multiclass predictions are generated using the class with the highest softmax probability.

## 8. Binary Intrusion Detection

The binary attack score is calculated as:

`Attack Score = 1 - P(Normal)`

An attack is detected when:

`Attack Score >= Operating Threshold`

Three operating modes are supported.

| Operating mode | Threshold | Accuracy | Macro F1 | Attack Recall | False Positive Rate |
|---|---:|---:|---:|---:|---:|
| High Sensitivity | 0.51 | 94.4204% | 93.2228% | 99.0322% | 15.7944% |
| Balanced | 0.63 | 94.8158% | 93.8945% | 97.0044% | 10.0316% |
| Low False Alarm | 0.64 | 94.7870% | 93.8760% | 96.7823% | 9.6325% |

The default operating mode is Balanced.

These thresholds were selected using the validation dataset. Their target performance is not guaranteed on unseen traffic.

## 9. Detection Error Analysis

| Operating mode | True Negatives | False Positives | False Negatives | True Positives |
|---|---:|---:|---:|---:|
| High Sensitivity | 9,074 | 1,702 | 231 | 23,637 |
| Balanced | 9,695 | 1,081 | 715 | 23,153 |
| Low False Alarm | 9,738 | 1,038 | 768 | 23,100 |

Increasing the detection threshold reduces false alarms while increasing the number of missed attacks.

## 10. Per-Attack Performance

| Attack category | Balanced Detection Recall | Multiclass Classification Recall |
|---|---:|---:|
| Analysis | 94.75% | 22.50% |
| Backdoor | 100.00% | 9.74% |
| DoS | 99.67% | 40.44% |
| Exploits | 98.98% | 75.45% |
| Fuzzers | 83.15% | 82.18% |
| Generic | 99.98% | 97.65% |
| Reconnaissance | 99.90% | 77.12% |
| Shellcode | 99.56% | 81.42% |
| Worms | 100.00% | 61.54% |

The model demonstrates stronger intrusion detection performance than attack category classification.

Backdoor attacks illustrate this distinction: all 349 validation Backdoor records were detected as attacks, but only 34 were correctly classified as Backdoor.

Fuzzers account for 613 of the 715 missed attacks in Balanced mode.

The Worms category contains only 26 validation records, limiting the reliability of conclusions about its performance.

## 11. Final Model Artifacts

The final ANN implementation uses the following generated artifacts:

- `models/ann/ann_final_multiclass.keras`
- `models/preprocessing/ann_log_preprocessor.joblib`
- `reports/ann/final_ann_configuration.json`
- `reports/ann/final_ann_artifact_manifest.csv`

Additional artifacts include experimental results, stability analysis reports, classification reports, confusion matrices, threshold optimization reports, and evaluation figures.

Generated model and preprocessing files must be available locally before running trained-model integration tests.

## 12. Artifact Verification

The final model and preprocessing pipeline were restored from disk and evaluated using the same validation dataset.

Verification results:

- Verified evaluation metrics: 51.
- Maximum metric difference: 0.0.
- Verified final artifacts: 25.
- Verified operating modes: 3.
- Model integrity verification: Passed.
- Preprocessor integrity verification: Passed.
- Prediction reproducibility: Passed.

SHA256 fingerprints are stored for artifact integrity verification.

## 13. Automated Testing

The ANN implementation includes 18 automated tests covering:

- Binary and multiclass architecture.
- Hidden layers and dropout configuration.
- Probability outputs.
- Attack probability aggregation.
- Operating threshold boundaries.
- Detection mode monotonicity.
- Classification metrics.
- Model serialization.
- Final artifact integrity.
- End-to-end inference compatibility.

Run the ANN tests with:

```powershell
$env:ANN_REQUIRE_ARTIFACTS = "1"
python -m pytest tests/test_ann_final.py -v
```

Run the complete project regression tests with:

```powershell
python -m pytest tests -v
```

### Test Results

| Component | Passed | Failed |
|---|---:|---:|
| Data Preprocessing | 19 | 0 |
| Random Forest | 13 | 0 |
| ANN | 18 | 0 |
| Total | 50 | 0 |

All 50 automated tests passed successfully on the development machine.

## 14. Limitations

- Multiclass performance remains affected by substantial class imbalance.
- Some attack categories share similar traffic characteristics.
- Minority attack categories have limited validation samples.
- Fuzzers remain challenging for binary intrusion detection.
- The selected thresholds may require reassessment under changing network conditions.
- Softmax-derived attack scores have not been established as calibrated probabilities.
- Validation performance does not establish real-world deployment performance.
- Official held-out test evaluation has not yet been performed.

## 15. Development Status

- ANN development: Completed.
- Experimental optimization: Completed.
- Random seed stability analysis: Completed.
- Final model selection: Completed.
- Threshold optimization: Completed.
- Artifact verification: Completed.
- Automated testing: Completed.
- Official test dataset evaluation: Pending.
- Explainable AI: Pending.
- Production prediction pipeline: Pending.
- Application integration: Pending.