# AI-101 — Machine Learning Assignment: Three Data Modalities

**Student:** Hassan Malik (verify official spelling)  
**Roll number:** 70175931  
**Section:** [ENTER SECTION]  
**Repository:** https://github.com/hassanmalik992019-alt/AI101-ML-Assignment-70175931

## Attempted tasks
This rebuild creates nine task workspaces to target the bonus. The three graded tasks must be one from each pool; list those three here after deciding which three you will defend in the viva. Other six are bonus attempts.

| Pool | ID | Task | Notebook | Report |
|---|---|---|---|---|
| A | A1 | Breast Cancer Diagnosis | [Notebook](A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb) | `A1_Breast_Cancer_Diagnosis/report/70175931_A1_Report.pdf` |
| A | A2 | Concrete Compressive Strength | [Notebook](A2_Concrete_Strength/A2_notebook.ipynb) | `A2_Concrete_Strength/report/70175931_A2_Report.pdf` |
| A | A3 | Dry Bean Variety Recognition | [Notebook](A3_Dry_Bean/A3_notebook.ipynb) | `A3_Dry_Bean/report/70175931_A3_Report.pdf` |
| B | B1 | Fraudulent Job Posting Detection | [Notebook](B1_Fake_Job_Postings/B1_notebook.ipynb) | `B1_Fake_Job_Postings/report/70175931_B1_Report.pdf` |
| B | B2 | Wine Critic Score Prediction | [Notebook](B2_Wine_Reviews/B2_notebook.ipynb) | `B2_Wine_Reviews/report/70175931_B2_Report.pdf` |
| B | B3 | Clothing Review Star Ratings | [Notebook](B3_Clothing_Reviews/B3_notebook.ipynb) | `B3_Clothing_Reviews/report/70175931_B3_Report.pdf` |
| C | C1 | English-to-Urdu Translation | [Notebook](C1_English_Urdu_Translation/C1_notebook.ipynb) | `C1_English_Urdu_Translation/report/70175931_C1_Report.pdf` |
| C | C2 | Abstractive BBC News Summarisation | [Notebook](C2_XSum_Summarisation/C2_notebook.ipynb) | `C2_XSum_Summarisation/report/70175931_C2_Report.pdf` |
| C | C3 | Flickr8k Image Captioning | [Notebook](C3_Flickr8k_Captioning/C3_notebook.ipynb) | `C3_Flickr8k_Captioning/report/70175931_C3_Report.pdf` |

## Folder contents
Each task folder contains one notebook, `data/README.md`, `figures/`, and `report/` with a report source template. Dataset files and model checkpoints are excluded from Git.

## Run
Python 3.11. Install `requirements.txt`. For Kaggle data, configure your own Kaggle account and download according to each task's data README. For Pool C, use Google Colab/Kaggle GPU and save checkpoints each epoch. Run each notebook top-to-bottom and commit the executed notebook with outputs.

## Reproducibility and integrity
Seed=42. Fit every scaler, imputer, encoder, vectorizer and tokenizer on training data only. Use the test set once. All metrics and figures must come from notebook outputs; no result is pre-filled or fabricated. Cite datasets/papers/adapted code. Read and understand all code and be ready to explain it in a viva. Disclose AI use in every report and in `AI_DISCLOSURE.md`.

## Completion status
This repository structure is a fresh rebuild. The notebooks contain task-specific experiment plans and execution cells; they still need dataset access, full training runs, saved outputs, analysis and report PDFs. Kaggle credentials and GPU runtime are not available to this GitHub integration, so no claim is made that those experiments have run.
