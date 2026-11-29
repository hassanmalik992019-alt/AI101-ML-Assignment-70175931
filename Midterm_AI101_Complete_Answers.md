# Intro to Artificial Intelligence — Midterm Answers

**The University of Lahore · Faculty of IT · Department of Intelligent Systems**  
**Instructor:** Dr. Muhammad Awais · **Date on paper:** 28-10-2026  
**Subject code:** ME02320|11

> Answers follow the questions in the supplied two-page examination paper. The paper's printed marks are internally inconsistent: Q1 is 20, Q2 is 10, and Q3 is labelled 7, but Q3(a), Q3(b), and Q3(c) show 5, 5, and 2 marks (12 total). The paper also states 40 total marks although the question headings sum to 37. This document preserves the printed allocation rather than silently changing it.

## Question 1 — Short questions [20]

### (i) Predictive AI vs. Generative AI
Predictive AI estimates a label or future value from input data (for example, whether a transaction is fraud). Generative AI learns patterns in data well enough to create new content such as text, images, or audio. Generative systems often need more and more varied training data because they must model many patterns and relationships in the data distribution, not just a target label.

### (ii) Word-level tokenization vs. BPE
Word-level tokenization treats each complete word as a separate token. Typos, slang, and new spellings may be absent from its vocabulary and become unknown tokens. Byte Pair Encoding (BPE) breaks words into reusable subword units, so an unfamiliar word can often be represented using known pieces.

### (iii) Sunny-highway data and heavy-rain city driving
This is a dataset/domain-distribution mismatch. The training data mostly represents sunny highways, not heavy rain, urban roads, pedestrians, reflections, or poor visibility. The model may therefore learn patterns that do not generalize to the rainy-city conditions and can make unsafe predictions.

### (iv) Incorrect labels in semi-supervised learning
Wrong labels can mislead the model. If pseudo-labels are generated from the small labeled set, errors can be reinforced and spread to many unlabeled examples (confirmation bias), reducing model accuracy.

### (v) Maximum Matching tokenization
Maximum Matching greedily selects the longest dictionary word that matches the text at the current position, then continues with the remaining text. It can segment incorrectly when a long match is not the intended word boundary, when the dictionary is incomplete, or when a word is unknown or ambiguous.

### (vi) 10-fold cross-validation on 400 rows
In 10-fold cross-validation, the data is divided into ten parts; each part is used once for validation while the other nine parts train the model. Every row contributes to training in most folds, and the estimate averages ten validation results. This is generally more stable and uses the small dataset more efficiently than relying on one 70/30 split. A separate untouched test set is still useful for final evaluation.

### (vii) Feature selection vs. feature extraction
Feature selection keeps a subset of the original variables. Feature extraction transforms the original variables into new representations or combinations. Selection is often preferred in healthcare because the retained variables (such as age or blood pressure) remain understandable and auditable by clinicians.

### (viii) Why future error cannot be guaranteed to be zero
Real-world data can contain irreducible noise, measurement errors, hidden factors, unseen cases, and changing conditions. Training data is only a sample of the world, so even a clean training set cannot guarantee perfect predictions on future observations.

### (ix) Collocation
A collocation is a combination of words that commonly and conventionally occur together. “Machine learning” is an established technical collocation. “Machine teaching” is grammatically possible, but it is not used with the same conventional frequency and meaning in ordinary technical language.

### (x) Fraud imbalance: 99.8% normal and 0.2% fraud
A model can obtain 99.8% accuracy by predicting every transaction as normal, while detecting no fraud at all. This makes accuracy alone misleading. A moderately balanced training set (through careful undersampling, oversampling, or class weighting) gives the learner more signal from the rare fraud class. Evaluation must still use a separate test set that preserves realistic class prevalence; report precision, recall, F1, and the precision–recall curve.

## Question 2 — Agricultural crop-management AI [10]

### (a) Data types and annotation [2]
- **Drone photos (RGB and infrared):** unstructured data; they are image arrays rather than a conventional row-and-column table.
- **Soil readings in JSON:** semi-structured data; JSON has keys and a defined hierarchy, but records can have nested or variable fields.
- **Farmer voice notes:** unstructured data; raw audio is not organized as a fixed tabular record.
- **Overall dataset:** semi-annotated. Expert labels exist for 2,000 fields, while the remaining 98,000 fields have photos and sensor data but no expert disease/yield labels.

### (b) Learning setting and use of 98,000 unlabeled fields [2]
Use **semi-supervised learning**, because a small labeled set (2,000 fields) is available alongside a much larger unlabeled set (98,000 fields). Train an initial model on labeled examples, use the unlabeled data to learn representations or generate high-confidence pseudo-labels, and retrain with carefully checked pseudo-labels. Confidence thresholds and expert review are important so incorrect pseudo-labels do not reinforce themselves. Active learning can also select uncertain or informative fields for agronomist labeling.

### (c) Output type for each feature [2]
1. **Disease level:** three-class categorical classification — Grade 0 (Healthy), Grade 1 (Mild Disease), or Grade 2 (Severe Disease).
2. **Final crop yield:** regression — a continuous numeric value in tons per hectare.
3. **Seven-day watering/fertilizer plan:** sequential action generation — an ordered schedule with daily dates or day indices, watering actions/amounts, and fertilizer actions/doses. Farmer speech must first be interpreted into relevant structured facts and constraints.

### (d) Preprocessing [2]
- **Drone images:** check corrupt files and labels; align RGB and infrared bands; resize to a consistent resolution; normalize pixel values; apply suitable training-only augmentation; and ensure field-level grouping so images from the same field do not leak across splits.
- **Soil JSON:** parse and validate the schema; map keys to consistent columns and units; handle missing values and invalid/outlier readings; align readings by field and timestamp; and scale numeric features where the model requires it.
- **Voice recordings:** preserve the original audio; remove severe noise where appropriate; detect/trim silence; standardize sample rate and channels; segment recordings; use dialect-aware speech recognition or audio representations; and verify/transcribe important agronomic entities such as crop, symptom, quantity, and timing.

### (e) Metrics under 2% severe disease prevalence [2]
Accuracy is misleading because predicting “not severe” for every field could achieve about 98% accuracy while missing nearly all severe cases.

- **Disease classification:** report severe-class precision, recall and F1; macro-F1; balanced accuracy; confusion matrix; and especially PR-AUC for the rare severe class. Choose the operating threshold based on the cost of missed disease.
- **Yield regression:** report MAE and RMSE in tons per hectare, and optionally R².
- **Seven-day schedule generation:** assess action-level precision/recall or exact/partial schedule match against expert schedules, plus agronomic safety/constraint violations and expert review. If schedule quality is evaluated as a forecast, use appropriate per-day error measures.

## Question 3 — Zero-day cyberattack detection [paper labels Q3 as 7 marks]

### (a) Why hypothesis h cannot be guaranteed to equal target function f [5]
Two important real-world reasons are:

1. **Incomplete and finite observations:** the learner sees only a limited sample of network traffic. A zero-day attack may be new or absent from the training examples, so the learner cannot infer every possible case perfectly.
2. **Noise and changing environment:** packet captures and labels can contain errors, benign and malicious traffic can look similar, and attacker behavior/network conditions change over time. The same observed features may not uniquely reveal the true class.

A further limitation is that the chosen hypothesis space H or model may not contain the exact target function. Therefore, learning can approximate f, but perfect equality cannot be guaranteed.

### (b) Most suitable data split and why [5]
Use a **chronological (time-based) split**, not a random split. Train on earlier traffic, validate on a later time window, and test on the latest unseen window. This reflects deployment, where the detector must identify future attacks using only past data, and it reduces leakage from near-duplicate or temporally correlated packets.

Because attacks are extremely rare (0.01%), construct the windows carefully so that validation and test contain enough attack incidents to measure performance. Keep packets from the same attack campaign/session or closely related flow in one split where possible; otherwise, related packets can appear in both training and test and inflate scores. Use stratification/group-aware allocation within time constraints only when it does not break chronology. Preserve the real class prevalence in the final test set and report the number of attack examples.

### (c) Streaming, batch training and random cross-validation [2]
At 100,000 packets per second, waiting to collect a large batch before updating can create unacceptable detection delay and may fail to adapt quickly to new attack patterns. A streaming or online/mini-batch pipeline can process traffic continuously and update incrementally. Random cross-validation mixes packets from different times or the same attack flows across folds, causing temporal/flow leakage and an unrealistically optimistic estimate; it also may leave folds with too few rare attacks.

---

## Study note
For Q3(b), the source paper prints **[5]** beside part (b), even though Q3 is headed **[07]** and the part marks total 12. This answer preserves the source labels. In a real deployment, cyberattack evaluation should additionally emphasize attack recall, precision, F1, PR-AUC, false positives per unit time, and detection latency rather than accuracy alone.
