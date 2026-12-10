## 8. Final EDA Findings and Preprocessing Decisions

### Dataset Overview

- Dataset: UNSW-NB15
- Training records: 175,341
- Original columns: 45
- Candidate input features: 42
- Numerical candidate features: 39
- Categorical candidate features: 3
- Target columns: label and attack_cat

### Key Findings

- The dataset contains 56,000 normal records and 119,341 attack records.
- The dataset contains nine attack categories and one normal traffic category.
- Significant class imbalance exists, particularly in multi-class classification.
- No inconsistencies were found between binary labels and attack categories.
- No missing, negative, or infinite numerical values were detected.
- The service column contains 94,168 unspecified service values.
- A total of 67,601 duplicate records were identified after excluding the ID column.
- There are 101,040 unique feature groups.
- Binary label conflicts affect 940 records across 229 feature groups.
- Multi-class label conflicts affect 30,528 records across 1,772 feature groups.
- No constant or near-constant features were detected using a 99% dominance threshold.
- Most numerical features exhibit strong positive skewness.
- Statistical outliers exist but may represent meaningful network behavior.
- Six numerical features have a zero interquartile range.
- Sixteen highly correlated feature pairs were identified.
- The is_ftp_login and ct_ftp_cmd columns are identical across all training records.
- The tcprtt feature equals the sum of synack and ackdat within numerical precision.

### Preprocessing Decisions

- Exclude the identifier and both target columns from model inputs.
- Remove is_ftp_login from the initial feature set.
- Retain 41 input features before encoding.
- Preserve unspecified service values as a separate category.
- Retain valid statistical outliers.
- Preserve conflicting labels and document their limitations.
- Compare training with and without duplicate records.
- Use stratified group-based splitting to prevent identical feature patterns from crossing training and validation sets.
- Apply one-hot encoding to categorical features.
- Fit all learned preprocessing transformations on the training partition only.
- Use unscaled numerical features for the Random Forest baseline.
- Apply standardization for ANN training.
- Evaluate logarithmic transformations for selected numerical features.
- Compare weighted and unweighted model configurations.
- Evaluate redundant feature removal through ablation experiments.

### Evaluation Strategy

- Macro F1-score as the primary evaluation metric.
- Precision, Recall, Accuracy, and Confusion Matrix.
- Per-class evaluation, with particular attention to rare attack categories.
- Consistent validation partitions for fair model comparisons.
- Final evaluation using the original held-out testing dataset.
- Report exact feature overlap between development and testing data.

### Conclusion

The exploratory analysis identified class imbalance, duplicate observations, conflicting labels, skewed numerical distributions, statistical outliers, and redundant features. These findings provide an evidence-based foundation for the preprocessing and model development stages.

The raw dataset remains unchanged.

EDA Status: COMPLETED.