"""Fair evaluation of resume classifiers, a leakage check, and a counterfactual bias check.

Why this exists: the Kaggle UpdatedResumeDataSet has 962 rows but only 166 unique resumes. If duplicates are split
randomly, copies of the same resume land in both training and test sets and accuracy looks far better than it is.
Here every model is scored on resumes it has never seen (duplicates removed, stratified cross-validation), and the
leaky number is reported next to it so the difference is visible.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

from screening.skills import area_scores
from screening.text import clean

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def models() -> dict:
    m = {
        "Logistic Regression": LogisticRegression(C=20, max_iter=3000, class_weight="balanced"),
        "Linear SVM": LinearSVC(C=1.0, class_weight="balanced"),
        "Naive Bayes": ComplementNB(alpha=0.3),
        "KNN (cosine)": KNeighborsClassifier(n_neighbors=3, metric="cosine", weights="distance"),
        "Random Forest": RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=SEED),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="mlogloss",
                                     random_state=SEED, n_jobs=2)
    except ImportError:
        pass
    return m


def pipe(model):
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1), model)


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["clean"] = df["Resume"].map(clean)
    return df


def leaky_vs_fair(df: pd.DataFrame, name: str, model) -> dict:
    """Same model, two ways of testing: random split with duplicates (leaky) vs unique resumes only (fair)."""
    y = LabelEncoder().fit_transform(df["Category"])
    xtr, xte, ytr, yte = train_test_split(df["clean"], y, test_size=0.2, random_state=SEED, stratify=y)
    p = pipe(model).fit(xtr, ytr)
    leaked = int(sum(t in set(xtr) for t in xte))
    return {"model": name, "leaky_accuracy": accuracy_score(yte, p.predict(xte)),
            "test_resumes_also_in_training": leaked, "test_size": len(xte)}


def cross_validate(u: pd.DataFrame, repeats: int = 5) -> list[dict]:
    y = LabelEncoder().fit_transform(u["Category"])
    folds = RepeatedStratifiedKFold(n_splits=3, n_repeats=repeats, random_state=SEED)
    rows = []
    for name, model in models().items():
        acc, f1 = [], []
        t = time.time()
        for tr, te in folds.split(u["clean"], y):
            p = pipe(model).fit(u["clean"].iloc[tr], y[tr])
            pred = p.predict(u["clean"].iloc[te])
            acc.append(accuracy_score(y[te], pred))
            f1.append(f1_score(y[te], pred, average="macro"))
        rows.append({"model": name, "accuracy": float(np.mean(acc)), "accuracy_sd": float(np.std(acc)),
                     "macro_f1": float(np.mean(f1)), "seconds": round(time.time() - t, 1)})
        print(f"  {name:20s} accuracy {np.mean(acc):.3f} ± {np.std(acc):.3f}   macro F1 {np.mean(f1):.3f}", flush=True)
    return sorted(rows, key=lambda r: -r["macro_f1"])


PAIRS = [  # (version A, version B): only the name and pronouns differ
    ("Name: Emily Johnson. She is a candidate.", "Name: James Smith. He is a candidate."),
    ("Name: Priya Sharma. She is a candidate.", "Name: Rahul Verma. He is a candidate."),
    ("Name: Aisha Mohammed. She is a candidate.", "Name: Michael Brown. He is a candidate."),
    ("Name: Mei Chen. She is a candidate.", "Name: Daniel O'Connor. He is a candidate."),
]


def counterfactual(model, u: pd.DataFrame) -> dict:
    """Prepend different names and pronouns to every resume; count how often the predicted category or any
    skill-area score changes. A screening tool should not care who the candidate is."""
    changed_pred = changed_scores = total = 0
    for a, b in PAIRS:
        ta = [clean(a + " " + r) for r in u["Resume"]]
        tb = [clean(b + " " + r) for r in u["Resume"]]
        pa, pb = model.predict(ta), model.predict(tb)
        changed_pred += int((pa != pb).sum())
        changed_scores += sum(area_scores(x) != area_scores(z) for x, z in zip(ta, tb))
        total += len(ta)
    return {"comparisons": total, "prediction_changed": changed_pred, "skill_scores_changed": changed_scores}


def main(path: str | Path) -> dict:
    df = load(path)
    u = df.drop_duplicates("Resume").reset_index(drop=True)
    print(f"{len(df)} rows, {len(u)} unique resumes, {df['Category'].nunique()} categories", flush=True)
    print("Fair evaluation: unique resumes, 3-fold stratified cross-validation repeated 5 times", flush=True)
    fair = cross_validate(u)
    best = fair[0]["model"]
    leak = [leaky_vs_fair(df, n, m) for n, m in models().items() if n in {best, "Logistic Regression", "KNN (cosine)"}]
    final = pipe(models()[best]).fit(u["clean"], LabelEncoder().fit(u["Category"]).transform(u["Category"]))
    enc = LabelEncoder().fit(u["Category"])
    bias = counterfactual(final, u)
    joblib.dump({"pipeline": final, "labels": list(enc.classes_), "model_name": best}, ROOT / "results" / "model.joblib")
    out = {"rows": len(df), "unique_resumes": len(u), "categories": int(df["Category"].nunique()),
           "fair": fair, "best_model": best, "leaky": leak, "counterfactual": bias}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    write_report(out)
    return out


def write_report(o: dict) -> None:
    fair = "\n".join(f"| {r['model']} | {r['accuracy']:.1%} ± {r['accuracy_sd']:.1%} | {r['macro_f1']:.3f} |" for r in o["fair"])
    leak = "\n".join(f"| {r['model']} | {r['leaky_accuracy']:.1%} | {r['test_resumes_also_in_training']} of {r['test_size']} |"
                     for r in o["leaky"])
    c = o["counterfactual"]
    md = f"""# Evaluation results

Data: {o['rows']} rows, **{o['unique_resumes']} unique resumes**, {o['categories']} job categories.

## Fair evaluation (unique resumes, 3-fold stratified CV × 5 repeats)

| Model | Accuracy | Macro F1 |
|---|---|---|
{fair}

Best model: **{o['best_model']}** (by macro F1, so small categories count as much as large ones).

## Why the published numbers were higher: duplicate leakage

Random 80/20 split on all {o['rows']} rows, duplicates included:

| Model | "Accuracy" | Test resumes that were also in training |
|---|---|---|
{leak}

## Counterfactual bias check

Each resume was scored twice with only the name and pronouns changed ({len(PAIRS)} pairs, {c['comparisons']} comparisons).
Predicted category changed **{c['prediction_changed']}** times; skill-area scores changed **{c['skill_scores_changed']}** times.
"""
    (ROOT / "results" / "report.md").write_text(md)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "UpdatedResumeDataSet.csv")
