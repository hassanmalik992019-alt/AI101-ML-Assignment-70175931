# AI101 Machine Learning Assignment — Task A2 + Midterm

Repository for the two supplied AI-101 documents.

## Assignment B — Midterm answers
- `Midterm_AI101_Complete_Answers.md` — answers to every question and subpart in Q1, Q2 and Q3, preserving the paper's wording and printed marks.
- Note: the source paper's mark totals are internally inconsistent; the answer file records that without silently changing the paper.

## Assignment A — Task A2: Predicting Concrete Compressive Strength
- `Task_A2_Concrete/A2_notebook.ipynb` — guided notebook.
- `Task_A2_Concrete/train.py` — reproducible regression pipeline.
- `Task_A2_Concrete/REPORT_GUIDE.md` — instructions for transferring measured outputs into the supplied two-column PDF template.
- `Task_A2_Concrete/outputs/` — generated metrics, figures, model, predictions and report after running the pipeline.
- `requirements.txt` — Python dependencies.
- `.github/workflows/task-a2.yml` — runs the experiment on pushes affecting Task A2 and uploads the generated outputs as a workflow artifact.

## Run Task A2 locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python Task_A2_Concrete/train.py
```

The pipeline fetches UCI Concrete Compressive Strength (ID 165), removes exact duplicate rows, engineers water/cement ratio and log-age, uses a seeded 70/15/15 split, compares five regressors, tunes only on training data, selects by validation RMSE and reports all models on the same held-out test set. No metric is hard-coded or fabricated.

**Dataset:** https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength  
**Citation:** Yeh, I.-C. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5PK67. Licensed CC BY 4.0.

## Before submitting
1. Add your actual name and section to the notebook and report template.
2. Run the Task A2 pipeline and inspect the generated metrics and plots.
3. Transfer the measured values and figures into the course-provided two-column PDF template; the script generates a metrics-backed Markdown report, not a formatted PDF.
4. Review the AI-use disclosure and edit it to accurately reflect your use and verification.
5. Do not claim the experiment has been verified until you have inspected the successful run. Model predictions are not a substitute for laboratory testing.

**Software reference:** Pedregosa et al. (2011), “Scikit-learn: Machine Learning in Python,” *JMLR*, 12, 2825–2830.
