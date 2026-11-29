# A1 dataset access

**Dataset:** sklearn.datasets.load_breast_cancer

**Required experiments:** Use sklearn breast cancer dataset. sklearn target 0=malignant, 1=benign; invert target so malignant=1. EDA class counts, summary stats, correlation heatmap. Stratified 80/20. Pipeline scaler + LogisticRegression, RBF SVC, RandomForest. GridSearchCV 5-fold for LR/SVC. Threshold on train CV/validation to recall>=.95; report precision cost. Feature importances and correlated-feature drop experiment.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
