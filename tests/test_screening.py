"""Tests on synthetic resumes (the Kaggle dataset is not committed)."""
import pandas as pd

from screening.evaluate import counterfactual, cross_validate, pipe
from screening.skills import area_scores, recommend
from screening.text import clean
from sklearn.svm import LinearSVC

DS = "python machine learning statistics regression probability data mining sql tableau supervised learning project years"
WEB = "web design branding graphic design seo logo design html css typescript leadership team work design"
SALES = "sales lead generation cold calling customer service retail b2b crm leadership management project years"


def synthetic(n=6):
    rows = []
    for i in range(n):
        for cat, base in [("Data Science", DS), ("Web Designing", WEB), ("Sales", SALES)]:
            rows.append({"Category": cat, "Resume": f"{base} extra{i} item{i}"})
    df = pd.DataFrame(rows)
    df["clean"] = df["Resume"].map(clean)
    return df


def test_clean_removes_urls_digits_punctuation():
    assert clean("Visit https://x.com! Python 3.10, SQL.") == "visit python sql"


def test_whole_word_matching():
    assert area_scores(clean("I like bananas"))["Machine learning"] == 0  # 'ann' inside 'bananas' must not count
    assert area_scores(clean("ANN models"))["Machine learning"] == 1


def test_recommend_needs_enough_content():
    assert recommend(area_scores(clean("python"))) is None
    assert recommend(area_scores(clean(DS + " analytics visualization data algorithm natural language processing")))\
        == "Data Scientist"


def test_cross_validation_on_synthetic_data_is_accurate():
    rows = cross_validate(synthetic(), repeats=1)
    assert {r["model"] for r in rows} >= {"Logistic Regression", "Linear SVM", "KNN (cosine)"}
    assert rows[0]["accuracy"] > 0.9


def test_name_and_pronoun_swap_does_not_change_prediction():
    df = synthetic()
    model = pipe(LinearSVC()).fit(df["clean"], df["Category"])
    out = counterfactual(model, df)
    assert out["comparisons"] == 4 * len(df)
    assert out["prediction_changed"] == 0 and out["skill_scores_changed"] == 0
