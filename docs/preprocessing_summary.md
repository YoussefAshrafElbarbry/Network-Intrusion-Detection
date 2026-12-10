# Data Preprocessing Summary

## 1. Overview

- Dataset: UNSW-NB15
- Original records: 175,341
- Original columns: 45
- Selected input features: 41
- Numerical features: 38
- Categorical features: 3
- Encoded features: 193
- Classification tasks: Binary and Multi-class

## 2. Dataset Validation

The dataset validation module verifies:

- Required column names.
- Numerical and categorical data types.
- Missing, negative, and infinite values.
- Valid binary labels and attack categories.
- Consistency between binary and multi-class targets.

All validation checks passed on the original training dataset.

## 3. Feature Selection

The following columns were excluded from model inputs:

- `id`: Record identifier.
- `label`: Binary classification target.
- `attack_cat`: Multi-class classification target.
- `is_ftp_login`: Identical to `ct_ftp_cmd` in the training dataset.

The remaining 41 input features were retained.

## 4. Target Preparation

Binary classification:

- 0: Normal
- 1: Attack

Multi-class classification mapping:

| ID | Category |
|---|---|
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

Encoding, decoding, and target consistency checks passed.

## 5. Feature Group Generation

- Total records: 175,341
- Unique feature groups: 101,040
- Repeated groups: 9,748
- Largest group: 415 records
- Records involved in repeated groups: 84,049

Identical feature patterns were assigned to the same group to prevent exact duplicate leakage during data splitting.

## 6. Train-Validation Splitting

StratifiedGroupKFold was used to select an approximately 80/20 train-validation split.

| Metric | Result |
|---|---:|
| Training records | 140,273 |
| Validation records | 35,068 |
| Training groups | 80,848 |
| Validation groups | 20,192 |
| Shared records | 0 |
| Shared feature groups | 0 |
| Missing records | 0 |
| Training classes | 10 |
| Validation classes | 10 |

The split preserves class proportions closely and passed the reproducibility test.

The original testing dataset remains reserved for final evaluation.

## 7. Categorical Encoding

One-Hot Encoding was applied to:

- proto: 133 encoded columns.
- service: 13 encoded columns.
- state: 9 encoded columns.

The encoder was fitted exclusively on the training partition.

Unknown categories are handled using `handle_unknown="ignore"`.

Total output features: 193.

## 8. Preprocessing Pipelines

| Pipeline | Encoding | Scaling | Log Transformation |
|---|---|---|---|
| Random Forest | One-Hot | No | No |
| ANN Standard | One-Hot | StandardScaler | No |
| ANN Log | One-Hot | StandardScaler | Selected features |

The Random Forest pipeline produces a sparse CSR matrix.

The ANN pipelines produce dense numerical arrays, converted to float32 for training.

All learned preprocessing transformations were fitted exclusively on the training partition.

## 9. Log Transformation Experiment

Log transformation was applied to 16 selected numerical features.

Absolute skewness decreased in all 16 features.

Examples:

| Feature | Original Skewness | After Log | Reduction |
|---|---:|---:|---:|
| dur | 7.5031 | 3.3574 | 55.25% |
| spkts | 38.9735 | 1.1231 | 97.12% |
| sbytes | 43.4452 | 1.1804 | 97.28% |
| dbytes | 41.5830 | 0.3679 | 99.12% |
| sload | 8.4978 | -0.4717 | 94.45% |

The effect of this transformation on classification performance will be evaluated during model development.

## 10. Saved Artifacts

| Artifact | Size |
|---|---:|
| rf_preprocessor.joblib | 1.98 KB |
| ann_standard_preprocessor.joblib | 3.11 KB |
| ann_log_preprocessor.joblib | 3.34 KB |

The train-validation indices were saved in `split_indices.npz`, together with the dataset SHA-256 hash and feature names.

All three preprocessors were successfully restored and verified using 100 validation records.

Maximum observed transformation difference: 0.0.

Generated artifacts and raw datasets are intended to remain outside version control and can be regenerated from the project code.

## 11. Automated Testing

Testing framework: pytest

| Metric | Result |
|---|---:|
| Total tests | 19 |
| Passed | 19 |
| Failed | 0 |
| Pass rate | 100% |
| Execution time | 2.61 seconds |

Tests cover data loading, schema validation, feature selection, target encoding, group-based splitting, leakage prevention, unknown categories, standardization, logarithmic transformation, and artifact serialization.

## 12. Dataset Limitations

- Class imbalance remains present and will be addressed through model experiments.
- Conflicting labels and valid statistical outliers are retained.
- Duplicate removal will be evaluated as a separate experiment.
- Exact feature overlap with the original testing dataset will be assessed during final evaluation.

## 13. Conclusion

The preprocessing stage successfully produced reproducible and validated model inputs.

Three reusable preprocessing pipelines are ready for model development and comparison.

The original raw datasets remain unchanged.

Preprocessing Status: COMPLETED.