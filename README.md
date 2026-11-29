# AI-101 Machine Learning Assignment — Hassan Malik

**Roll number:** 70175931  
**Section:** BSES Section C  
**University:** The University of Lahore  
**Repository:** https://github.com/hassanmalik992019-alt/AI101-ML-Assignment-70175931

## Scope
This repository has workspaces and experiment scripts for all nine tasks in the instructor's Fall 2026 brief. The minimum graded submission is one task from each pool; nine fully completed tasks and nine reports are required for bonus eligibility. All nine are currently being prepared.

| Pool | ID | Task | Dataset |
|---|---|---|---|
| A | A1 | Breast Cancer Diagnosis | UCI / scikit-learn |
| A | A2 | Concrete Strength | UCI ID 165 |
| A | A3 | Dry Bean Varieties | UCI ID 602 |
| B | B1 | Fake Job Postings | EMSCAD / Kaggle |
| B | B2 | Wine Review Scores | WineEnthusiast / Kaggle |
| B | B3 | Clothing Review Ratings | Women's E-Commerce / Kaggle |
| C | C1 | English-to-Urdu Translation | OPUS-100 en-ur |
| C | C2 | News Summarisation | XSum |
| C | C3 | Image Captioning | Flickr8k |

## Files and execution
Each task has a notebook, a Python experiment script, a `data/README.md`, a `figures/` directory, and a `report/source/report.tex` template. For each task, open its folder and run its notebook top-to-bottom. Install root dependencies with `pip install -r requirements.txt`. Put the downloaded datasets in that task's `data/` directory as described in its data README. Do not commit raw datasets, API keys, or large model weights.

A1/A2/A3 use UCI or scikit-learn data loaders. B1/B2/B3 require the corresponding Kaggle CSV downloaded with the student's own Kaggle account. C1/C2 require Hugging Face datasets and pretrained model downloads; C3 requires the Flickr8k image and caption files. C tasks require a GPU for practical training.

## Important completion status — read before submission
**This repository is not yet a finished or verified assignment submission.** Experiment scripts and notebook launchers have been added, but they have not been executed end-to-end against all source datasets in the student's environment. No final task PDF reports or verified test metrics have been supplied. Some task-specific rubric items still need completion/verification in the scripts (including all required comparisons, analysis and visualisations). Do not submit this repository as complete until every selected notebook runs, all rubric requirements are satisfied, the report values are copied from real outputs, and the reports are checked.

## Required final steps from the assignment PDF
1. Execute all nine notebooks if claiming the all-nine bonus; otherwise complete at least one from each pool.
2. For every attempted task, save the executed notebook with outputs, generated figures, and `report/70XXXXXX_<TASKID>_Report.pdf` (replace with roll 70175931).
3. Each report must use A4, 10-pt IEEE double-column layout, at most two pages of content, mandatory sections in the instructor's order, at least one table and one figure, AI disclosure and references.
4. Confirm every reported value matches notebook output; no fabricated metrics or figures.
5. Make at least five meaningful commits per task while actually working. Add an annotated `submission` tag after final verification.
6. Follow the instructor's visibility instructions: keep private while working, make public at submission time, verify in an incognito browser, and share the link with the Class Representative.
7. The assignment deadline printed in the brief is Monday, 30 November 2026.

## Academic integrity and AI disclosure
AI assistance is permitted but must be disclosed per task. Read `AI_DISCLOSURE.md`, update it to list exactly which code/report sections were AI-assisted and how you personally verified them. You must understand and be able to explain all work in the viva.
