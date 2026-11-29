# A3 dataset access

**Dataset:** UCI ID 602 via ucimlrepo

**Required experiments:** Load UCI id 602. EDA class counts, five feature boxplots, correlation matrix, PCA scatter. Stratified 70/15/15 split. StandardScaler fitted on train only. Multinomial LogisticRegression, RBF SVC, RandomForest, MLP. Compare class_weight None/balanced. Tune on validation only. PCA k=2,4,8,16 and macro-F1 curve. Report accuracy, macro/weighted F1, per-class metrics and 7x7 confusion matrix.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
