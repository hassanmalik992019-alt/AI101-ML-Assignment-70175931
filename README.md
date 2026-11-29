# AI101 Machine Learning Assignment — Task A2

Original implementation of **Predicting Concrete Compressive Strength**.

## Structure
- `Task_A2_Concrete/A2_notebook.ipynb` — guided notebook.
- `Task_A2_Concrete/train.py` — complete reproducible pipeline.
- `Task_A2_Concrete/outputs/` — generated metrics, figures, model, predictions and report.
- `requirements.txt` — dependencies.

## Run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python Task_A2_Concrete/train.py
```

The code downloads UCI Concrete Compressive Strength (ID 165), removes duplicate rows, engineers water/cement ratio and log-age, uses a seeded 70/15/15 split, compares five regressors, tunes only on training data, selects by validation RMSE and reports every model on the same held-out test set. Runtime outputs are not fabricated or pre-filled.

Dataset: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

Before submission, fill in student details, execute the notebook, inspect the figures and metrics, complete the supplied two-column report template and make the AI disclosure accurate. Predictions are not a substitute for laboratory testing.

References: I.-C. Yeh (1998), *Cement and Concrete Research*, 28(12), 1797–1808; F. Pedregosa et al. (2011), *JMLR*, 12, 2825–2830.