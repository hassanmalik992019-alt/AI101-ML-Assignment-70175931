# B1 dataset access

**Dataset:** Kaggle shivamb/real-or-fake-fake-jobposting-prediction

**Required experiments:** Download Kaggle file using kaggle CLI. EDA missingness, fraud ratio, text lengths by class and fraud by logo/employment type. Stratified 70/15/15. Combine binary flags, missing indicators, top categories, text length/word counts and word uni/bi-gram TF-IDF (~20k). LogisticRegression, LinearSVC, ComplementNB, RandomForest. Train-only class weighting/oversampling. Pick threshold on validation. Mandatory structured-only/text-only/combined ablation. Report precision/recall/F1 fraud, PR-AUC, ROC-AUC, confusion and PR curve; false positive analysis.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
