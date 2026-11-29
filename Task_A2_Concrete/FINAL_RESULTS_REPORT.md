# Task A2 — Predicting Concrete Compressive Strength

## 1. Introduction
This project estimates concrete compressive strength (MPa) from mixture proportions and curing age. Validation RMSE selected Histogram Gradient Boosting. On the held-out test set it achieved RMSE 4.777 MPa, MAE 3.311 MPa and R² 0.909.

## 2. Problem Statement
Given cement, slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate and age, learn a supervised regression function that predicts measured compressive strength in MPa. RMSE and MAE measure prediction error; R² measures explained variance.

## 3. Dataset Used
UCI Concrete Compressive Strength, dataset ID 165. Source: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength. The data contains 1,030 rows. Exact duplicate rows (25) were removed; there were no missing cells before cleaning, leaving 1,005 rows. Predictors are concrete mixture ingredients and curing age; target is compressive strength.

## 4. Dataset Statistics
| Property | Value |
|---|---:|
| Raw rows | 1,030 |
| Exact duplicates removed | 25 |
| Rows after cleaning | 1,005 |
| Engineered numeric predictors | 10 |
| Target range | 2.33–82.60 MPa |
| Target mean ± SD | 35.25 ± 16.28 MPa |
| Missing cells before cleaning | 0 |
| Train / validation / test | 703 / 151 / 151 |
| Random seed | 42 |

EDA figures: target distribution, correlation matrix, actual-vs-predicted, residuals, and permutation importance are available in the workflow artifact.

## 5. Methodology
### 5.1 Learning setting
Supervised regression. Compared a mean baseline, Linear Regression, Ridge Regression, Random Forest and Histogram Gradient Boosting. Engineered water-to-cement ratio and log(1 + age). Median imputation is contained in pipelines; linear models also standardize features.

### 5.2 Data split approach
A seeded 70/15/15 split (seed 42) was used. Hyperparameter search and shuffled three-fold cross-validation were restricted to the training partition. Validation RMSE selected the model; the test set remained held out until final evaluation. Exact duplicate rows were removed before splitting.

### 5.3 Selected parameter settings
| Model | Selected settings |
|---|---|
| Ridge | alpha = 1 |
| Random Forest | max_depth = 24; min_samples_leaf = 1; n_estimators = 200 |
| Histogram Gradient Boosting | learning_rate = 0.1; max_iter = 250; max_leaf_nodes = 15 |
| Linear Regression / Mean baseline | No tuned parameters |

## 6. Results and Analysis
### 6.1 Held-out test results
Every model was evaluated on the same 151 test rows.

| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---:|---:|---:|
| **Histogram Gradient Boosting** | **3.311** | **4.777** | **0.909** |
| Random Forest | 3.778 | 5.050 | 0.898 |
| Linear Regression | 5.758 | 7.315 | 0.787 |
| Ridge Regression | 5.770 | 7.317 | 0.787 |
| Mean baseline | 12.902 | 15.860 | -0.001 |

The selected model reduced RMSE by 69.9% relative to the mean baseline.

### 6.2 Analysis
Histogram Gradient Boosting was selected using validation RMSE (5.088 MPa) and achieved 4.777 MPa RMSE on the untouched test set. Random Forest was the second-best test model (5.050 MPa RMSE). Both tree ensembles outperformed the linear models, suggesting that nonlinear relationships and interactions among mixture ingredients and curing age matter for this dataset. Permutation importance ranked age and water-to-cement ratio as the two strongest predictive features in this fitted model; this is predictive association, not proof of causation. The model can make errors because the dataset does not encode every material, mixing, curing, or laboratory condition. Results may not transfer directly to other plants or materials. Predictions must not replace laboratory testing, building codes, or engineering judgement.

## 7. Conclusion
The reproducible comparison found Histogram Gradient Boosting to be the best of the five evaluated regressors on the validation-selected workflow. It achieved 3.311 MPa MAE, 4.777 MPa RMSE and 0.909 R² on the held-out test set. Future work should assess external validation, uncertainty intervals and additional material/process variables.

## AI Use Disclosure
Generative AI (ChatGPT, OpenAI) assisted with planning, code drafting and report organisation. The experiment was executed by GitHub Actions; the report metrics and figures were taken from that successful run. The student should inspect the outputs, confirm the course's AI-use policy, add their name/roll number/section, and take responsibility for the submitted work.

## References
[1] I.-C. Yeh, “Modeling of strength of high-performance concrete using artificial neural networks,” Cement and Concrete Research, 28(12), 1797–1808, 1998. Dataset record: UCI Machine Learning Repository, Concrete Compressive Strength, https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength.
[2] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, 12, 2825–2830, 2011.
