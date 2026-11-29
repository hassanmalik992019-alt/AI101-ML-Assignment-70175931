# AI-101 Machine Learning Assignment — Fall 2026

**Student:** Hassan Malik  
**Roll number:** 70175931  
**Section:** BSES Section C  
**Institution:** The University of Lahore  
**Repository:** https://github.com/hassanmalik992019-alt/AI101-ML-Assignment-70175931

## Task selection

The assignment requires one graded task from each pool. The selected graded tasks are **A2 (Concrete Strength), B3 (Clothing Review Ratings), and C3 (Image Captioning)**. The remaining six task folders are additional bonus workspaces. This selection follows the defaults previously presented in the planning discussion; the student must confirm it is accurate before submission.

| Pool | Graded task | Bonus workspaces |
|---|---|---|
| A — Numerical | A2 Concrete Strength | A1 Breast Cancer, A3 Dry Bean |
| B — Mixed numerical + text | B3 Clothing Review Ratings | B1 Fake Job Postings, B2 Wine Review Scores |
| C — Sequence-to-sequence | C3 Image Captioning | C1 English–Urdu Translation, C2 News Summarisation |

## Repository contents

Each task workspace contains a Python experiment script, a Jupyter notebook launcher, dataset acquisition instructions, a figures directory and a two-column IEEE report source template. Root dependencies are listed in `requirements.txt`. A GitHub Actions workflow compiles all nine Python scripts on pushes and pull requests.

## Verification status — not ready to submit

The latest GitHub Actions Python syntax workflow completed successfully. This verifies Python syntax only; it does **not** prove that datasets download, notebooks execute, model training completes, evaluation is correct, or the assignment rubric is satisfied.

**Outstanding requirements:**
- Execute the selected A2, B3 and C3 notebooks from top to bottom with saved outputs.
- Complete the three selected experiments against the exact instructor requirements, including all required model comparisons, ablations, error analyses and plots.
- Obtain B3 and C3 datasets from Kaggle using the student's own authorised Kaggle account; raw datasets and credentials must not be committed.
- Run C3 on a suitable GPU and record the actual hardware and training time.
- Generate and inspect the final PDFs named `70175931_A2_Report.pdf`, `70175931_B3_Report.pdf` and `70175931_C3_Report.pdf`. Every numeric claim must come from executed notebook outputs.
- If claiming the all-nine bonus, complete the same requirements and produce six additional reports for A1, A3, B1, B2, C1 and C2.
- Keep at least five meaningful, genuine development commits per attempted task. Do not manufacture commit history.
- Create the annotated `submission` tag only after the selected work is complete and verified.
- Keep the repository private while work is in progress. Make it public at submission time, verify it in an incognito browser, and send the link and task IDs to the Class Representative.

## Running

Use Python 3.11. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

Open the relevant `<TASKID>_notebook.ipynb` in Jupyter and execute all cells in order. Follow the task's `data/README.md` for the official dataset and required local placement. Pool C training is computationally intensive and should use Google Colab or Kaggle GPU as appropriate.

## Academic integrity and AI disclosure

AI assistance is disclosed in `AI_DISCLOSURE.md`. The scripts and documentation include AI-assisted content. The student must read and understand the code, personally run and verify the experiments, correct any issues, and ensure the final disclosure accurately states what was assisted and what was personally checked. Do not submit unexecuted notebooks or invented metrics.
