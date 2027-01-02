# ThreatLens: Multi-Model Classification for Cybersecurity Threat Detection

## 1. Objective & Architecture
ThreatLens benchmarks scikit-learn classifiers across three binary security tasks using three reusable core classes: `DataSetManager` (load, clean, split, preprocess), `ModelBenchmark` (train, evaluate, compare), and `Visualizer` (EDA and diagnostic plots). Each dataset has a dedicated pipeline orchestrated by `main.py`.

All experiments use a stratified 80/20 split (`random_state=42`), with imputers and scalers fitted **only on the training set** to prevent data leakage.

## 2. Datasets
| Dataset | Positive Class | Cleaned Rows | Split (Neg/Pos) | Key Challenge |
|---|---|---:|---|---|
| Network (CSE-CIC-IDS2018, 03-02-2018) | Bot | 80,463 (from 100k sample) | 82% / 18% | Class imbalance, `inf` values, hidden duplicates |
| Web Phishing | Phishing | 11,256 | 50% / 50% | Mixed feature scales, `-1` placeholders |
| Android (Drebin) | Malware | 7,261 | 76% / 24% | Sparse binary features, `?` values, overfitting |

## 3. Results (Test F1)
Models compared: Logistic Regression (scaled/unscaled), KNN (`k=3, 11`), Decision Tree (unlimited / `max_depth=5`), Random Forest, Gradient Boosting, and SVC (RBF, skipped on Network due to runtime).

| Model | Network | Phishing | Android |
|---|---:|---:|---:|
| Logistic Regression (scaled) | 0.970 | 0.940 | 0.935 |
| Logistic Regression (unscaled) | 0.954 | 0.802 | 0.927 |
| KNN (`k=3`) | 0.998 | 0.932 | 0.927 |
| KNN (`k=11`) | 0.998 | 0.930 | 0.912 |
| Decision Tree (unlimited) | 0.998 | 0.932 | 0.879 |
| Decision Tree (`max_depth=5`) | 0.997 | 0.916 | 0.821 |
| Random Forest | 0.997 | **0.959** | **0.944** |
| Gradient Boosting | **0.999** | 0.946 | 0.930 |
| SVC (RBF) | *not run* | 0.954 | **0.944** |

## 4. Key Findings
- **Best Models:** Gradient Boosting leads on Network (only 2 FP, 2 FN); Random Forest leads on Phishing and ties with SVC on Android. Prioritizing low false negatives favors Gradient Boosting (Network), Random Forest (Phishing), and scaled Logistic Regression (Android, 28 FN vs. 31 for Random Forest).
- **Overfitting vs. Underfitting:** Full-depth Decision Trees overfit on Phishing (1.000 train F1 → 0.932 test) and Android (1.000 → 0.879); `max_depth=5` underfits Android (0.821). Ensembles generalize consistently.
- **Scaling & Imbalance:** Scaling boosts Logistic Regression F1 on Phishing from 0.802 to 0.940. On imbalanced Network traffic, 99.0% accuracy on scaled Logistic Regression still misses 161 Bot flows, proving Recall, F1, and FN counts are essential.

## 5. Challenges Faced
- **Data Quality & Leakage Prevention:** CIC-IDS2018 had leading spaces in headers, `inf` flow-rate values, and 19,537 hidden duplicates revealed only after dropping `Timestamp` and `Dst Port`. Phishing had 174 hidden duplicates after dropping `url`, and Android contained `?` strings. Cleaning before splitting and fitting preprocessors strictly on `X_train` prevented train/test leakage.
- **Compute & Latency Constraints:** `SVC (RBF)` was too slow on the 100k-row Network sample and was replaced by `GradientBoosting`, while KNN showed slow inference (~11.4–11.8s on 16k test flows).
- **Non-Convergence & Skewed Scales:** Unscaled Logistic Regression failed to converge within 1,000 iterations on mixed-scale features, demonstrating why `StandardScaler` is required for linear and distance-based models.
- **Scope Limitations:** Single 80/20 split without cross-validation or hyperparameter tuning, and the Network study covers only one capture day and attack type (`Bot`).

## 6. Team & Contributions
| Member | Core Class | Dataset Pipeline & Study | Additional Work |
|---|---|---|---|
| **Zaryan** (Team Lead) | `ModelBenchmark` | Network Intrusion (`03-02-2018`) | Integration (`main.py`), final report, `README.md`, testing |
| **Hamza** | `Visualizer` | Android Malware (Drebin) | EDA & diagnostic figure styling |
| **Mojassim** | `DataSetManager` | Web Phishing | `DataSetManager` unit tests |
