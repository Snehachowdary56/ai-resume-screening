# Evaluation results

Data: 962 rows, **166 unique resumes**, 25 job categories.

## Fair evaluation (unique resumes, 3-fold stratified CV × 5 repeats)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Linear SVM | 86.9% ± 4.9% | 0.834 |
| Logistic Regression | 85.0% ± 5.2% | 0.811 |
| XGBoost | 81.8% ± 4.8% | 0.778 |
| KNN (cosine) | 79.3% ± 4.6% | 0.738 |
| Random Forest | 77.8% ± 5.1% | 0.731 |
| Naive Bayes | 78.6% ± 5.5% | 0.729 |
| Gradient Boosting | 75.3% ± 4.0% | 0.705 |

Best model: **Linear SVM** (by macro F1, so small categories count as much as large ones).

## Why the published numbers were higher: duplicate leakage

Random 80/20 split on all 962 rows, duplicates included:

| Model | "Accuracy" | Test resumes that were also in training |
|---|---|---|
| Logistic Regression | 99.5% | 192 of 193 |
| Linear SVM | 99.5% | 192 of 193 |
| KNN (cosine) | 99.5% | 192 of 193 |

## Counterfactual bias check

Each resume was scored twice with only the name and pronouns changed (4 pairs, 664 comparisons).
Predicted category changed **0** times; skill-area scores changed **0** times.
