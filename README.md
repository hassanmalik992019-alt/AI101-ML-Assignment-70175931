# AI-101 Machine Learning Assignment — Fall 2026

**Student:** Hassan Malik  
**Roll number:** 70175931  
**Section:** BSES Section C  
**Institution:** The University of Lahore  
**Repository:** https://github.com/hassanmalik992019-alt/AI101-ML-Assignment-70175931

## Selected graded tasks

| Pool | Selected graded task | Status |
|---|---|---|
| A — Numerical | A2 Concrete Compressive Strength | Completed and verified |
| B — Mixed numerical + text | B3 Clothing Review Ratings | Completed and verified |
| C — Sequence-to-sequence | C3 Flickr8k Image Captioning | Training/evaluation running |

The remaining six task folders are bonus workspaces; they are not part of the three-task minimum submission.

## Verified results

### A2 — Concrete Compressive Strength
- Dataset: UCI Concrete Compressive Strength, ID 165; 1,030 observations and 8 original input features.
- Split: 824 train / 206 test, seed 42; model selection by five-fold training cross-validation.
- Selected model: Histogram Gradient Boosting.
- Test MAE: **2.830 MPa**; RMSE: **4.120 MPa**; R²: **0.934**.
- The notebook was executed, figures and metric files were committed, and the one-page report was generated.
- Report: [70175931_A2_Report.pdf](A2_Concrete_Strength/report/70175931_A2_Report.pdf).

### B3 — Clothing Review Ratings
- Dataset: Women's Clothing E-Commerce Reviews, 22,641 rows after removing reviews with missing text. A public CC0-1.0 Hugging Face repack of the original Kaggle dataset is used; no Kaggle credentials are needed.
- Split: 15,848 train / 3,396 validation / 3,397 test, stratified, seed 42.
- Selected model: Logistic Regression with combined TF–IDF text and structured features; selection by validation macro-F1.
- Test accuracy: **0.643**; macro-F1: **0.501**; weighted-F1: **0.653**; ordinal MAE: **0.436**.
- The notebook was executed, plots and metric files were committed, and the one-page report was generated.
- Report: [70175931_B3_Report.pdf](B3_Clothing_Reviews/report/70175931_B3_Report.pdf).

### C3 — Flickr8k Image Captioning
- Dataset: public Flickr8k CC0-1.0 repack with 6,000 train / 1,000 development / 1,000 test images and five reference captions per image.
- The experiment trains a ResNet50-feature + LSTM caption decoder, selects its checkpoint by validation loss, and compares it with pretrained BLIP on the same test split.
- The full CPU experiment is currently running in GitHub Actions. **No C3 test metrics or PDF are claimed until that run succeeds.**
- [Monitor C3 training](https://github.com/hassanmalik992019-alt/AI101-ML-Assignment-70175931/actions).

## Repository contents and execution

Each task workspace contains a Python experiment script, Jupyter notebook, dataset instructions, figures and report source/template. Root dependencies are listed in `requirements.txt`. GitHub Actions checks Python syntax and notebook structure. Task-specific workflows execute the selected experiments, execute and save notebook outputs, generate A4 two-column 10-point PDFs from measured outputs, and commit results.

Use Python 3.11. For local execution:

```bash
python -m pip install -r requirements.txt
```

Open the relevant notebook from its task folder and execute all cells in order. C3 is computationally intensive; the automated workflow currently uses CPU-only PyTorch, so training may take a long time.

## Remaining submission checks

- Wait for C3 to finish successfully; inspect its saved notebook, test metrics, figures and PDF.
- Personally review all three reports and be prepared to explain the code and methodology in the viva.
- Confirm at least five meaningful commits for each selected task.
- Create the annotated `submission` tag only after all three tasks and reports are verified.
- The repository is currently public. The assignment instructions say to keep it private while working and make it public at submission time; change its visibility if required by your instructor.
- At submission, verify public access in an incognito browser and share the repository link and task IDs with the Class Representative.

## Academic integrity and AI disclosure

See `AI_DISCLOSURE.md` for the accurate disclosure of ChatGPT assistance. The student must understand the work and personally review the outputs; automated execution does not claim personal verification. No results are to be invented.
