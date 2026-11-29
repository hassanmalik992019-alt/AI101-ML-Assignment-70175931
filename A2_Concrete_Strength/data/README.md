# A2 dataset access

**Dataset:** UCI ID 165 via ucimlrepo

**Required experiments:** Load UCI id 165. EDA histograms, target correlations, strength-age and strength-water/cement scatter. Add water/cement and log(age). 80/20 split; 5-fold CV; LinearRegression, PolynomialFeatures+Ridge, RandomForestRegressor, HistGradientBoostingRegressor, MLPRegressor. Tune polynomial degree/alpha and tree depth/estimators. Compare engineered features in/out. Report CV RMSE mean/std, test metrics, predicted-vs-actual and residual plots.

Download from the official source and follow its licence/terms. Do not commit raw datasets or credentials. For Kaggle, configure your own Kaggle API credentials outside this repository, then run `kaggle datasets download -d <dataset-slug> --unzip -p data/`. For UCI use `ucimlrepo`; for Hugging Face use `datasets.load_dataset` with the specified config. Record source/version, download date, raw/cleaned counts and citation in the notebook.
