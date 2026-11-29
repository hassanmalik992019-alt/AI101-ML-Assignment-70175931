# B3 — Clothing Review Star Ratings

Dataset: Women's E-Commerce Clothing Reviews / Kaggle. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Drop empty review text, merge title and text. Do NOT use Recommended IND as a feature (target leakage). Stratified 70/15/15 split; TF-IDF plus numeric/category features; Logistic Regression, Linear SVM and tree model; class weighting; structured/text/combined ablation; 3-class reframing; macro-F1, weighted-F1, ordinal MAE, confusion matrix and error examples. No results are claimed here yet.