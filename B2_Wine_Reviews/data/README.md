# B2 dataset access

**Dataset:** Kaggle zynicide/wine-reviews, winemag-data-130k-v2.csv

**Required experiments:** Download Kaggle CSV. Remove exact duplicates before split. EDA points/price/log-price, top 10 countries/varieties, description length. 80/10/10 split. log(price), median imputation+missing indicator, top-N categories/Other, TF-IDF description. Mean baseline, Ridge, LinearSVR/SGDRegressor, HistGradientBoosting or LightGBM. Mandatory metadata-only/text-only/combined ablation. Report metrics for each, residual plot, MAE score bands, Ridge coefficients and dedup impact.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
