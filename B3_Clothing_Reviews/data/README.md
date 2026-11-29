# B3 dataset access

**Dataset:** Kaggle nicapotato/womens-ecommerce-clothing-reviews

**Required experiments:** Download Kaggle CSV. Drop empty review text and merge title/text. Explicitly exclude Recommended IND (target leakage). EDA rating distribution, length/rating, age, department. Stratified 70/15/15. TF-IDF plus Age, log1p feedback, length, one-hot Division/Department/Class. LogisticRegression, LinearSVC, RandomForest; class-weight comparison. Structured/text/combined ablation. Reframe 1-2 negative, 3 neutral, 4-5 positive. Report accuracy, macro/weighted F1, per-class recall, 5x5 confusion and ordinal MAE; three error examples.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
