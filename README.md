# AI Resume Screening: From Bias to Brilliance

![ci](https://github.com/Snehachowdary56/ai-resume-screening/actions/workflows/ci.yml/badge.svg)

An NLP resume-screening tool that scores candidates on the skills in their resume text, not on names, photos or
formatting. It started as my BTech capstone (team of 3: D. Jyothi, G. Sneha, D. Jayalakshmi; paper accepted by IJETRM).
This repo is my rebuild of it, with a fair evaluation and a working app.

## What it does

- **Classifies** each resume into one of 25 job categories with a TF-IDF + Linear SVM model.
- **Scores 17 skill areas** (data science, programming, management, sales, design and others) with whole-word matching.
- **Suggests a role** when the scores meet that role's minimums.
- **Ranks resumes** against a pasted job description by the share of its skill terms each resume mentions.
- Runs as a **Streamlit app**: upload PDFs and get a ranked table plus a skill chart for each resume.

## Results (reproducible: `python -m screening.evaluate data/UpdatedResumeDataSet.csv`)

The public dataset has 962 rows but only **166 unique resumes**. Every model below was tested only on resumes it had
never seen: duplicates removed, 3-fold stratified cross-validation repeated 5 times.

| Model | Accuracy | Macro F1 |
|---|---|---|
| **Linear SVM** | **86.9% ± 4.9%** | **0.834** |
| Logistic Regression | 85.0% ± 5.2% | 0.811 |
| XGBoost | 81.8% ± 4.8% | 0.778 |
| KNN (cosine) | 79.3% ± 4.6% | 0.738 |
| Naive Bayes | 78.6% ± 5.5% | 0.729 |
| Random Forest | 77.8% ± 5.1% | 0.731 |
| Gradient Boosting | 75.3% ± 4.0% | 0.705 |

**Duplicate leakage.** A random 80/20 split on all 962 rows puts 192 of the 193 test resumes into training too, and
accuracy jumps to 99.5%. That gap is why the numbers in this repo are lower than the ones in the original project,
and why I report only the deduplicated results.

**Name and pronoun swap test.** Each resume was scored again with only the candidate's name and pronouns changed
(4 pairs across genders and backgrounds, 664 comparisons). The predicted category changed 0 times and the skill
scores changed 0 times. Caveat: this passes partly by design, because pronouns are stop words and names unseen in
training get no weight. It shows the pipeline ignores who the candidate is. It does not prove the training data is
free of bias.

Full output: [`results/report.md`](results/report.md) and [`results/metrics.json`](results/metrics.json).

## What I fixed from the original app

| Original | Now |
|---|---|
| Loaded the trained model, then never used it | Model predicts the category for every resume |
| Accuracy reported on training data | Held-out cross-validation on unique resumes |
| Substring matching (e.g. "ann" counted inside "bananas") | Whole-word matching, tested |
| `PyPDF2.PdfFileReader` (removed in PyPDF2 3) | `pdfplumber` |
| Mislabelled areas ("Accounting" holding sales terms, "Finanace") | Relabelled and corrected |

## Run it

```bash
pip install -r requirements.txt
# put the Kaggle UpdatedResumeDataSet.csv in data/ (not committed: it contains real resumes)
python -m screening.evaluate data/UpdatedResumeDataSet.csv   # trains, evaluates, saves results/model.joblib
streamlit run app.py
python -m pytest -q                                          # tests use synthetic resumes
```

## Layout

```
screening/text.py      cleaning (URLs, punctuation, digits, non-ASCII)
screening/skills.py    17 skill areas, role rules, whole-word matching
screening/evaluate.py  model comparison, leakage check, counterfactual test, saves the best model
app.py                 Streamlit app
tests/                 5 tests on synthetic data; CI runs them on every push
```
