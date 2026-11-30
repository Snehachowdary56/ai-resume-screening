"""Streamlit app: upload resumes, get a predicted job category (trained model), skill-area scores and a ranking.

Run: streamlit run app.py   (train first with: python -m screening.evaluate path/to/UpdatedResumeDataSet.csv)
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pdfplumber
import streamlit as st

from screening.skills import AREAS, area_scores, recommend
from screening.text import clean

MODEL = Path(__file__).parent / "results" / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL) if MODEL.exists() else None


def pdf_text(file) -> str:
    with pdfplumber.open(file) as pdf:
        return " ".join(page.extract_text() or "" for page in pdf.pages)


def match_score(cleaned_resume: str, cleaned_jd: str) -> float:
    """Share of the job description's skill terms that the resume mentions (0-100)."""
    if not cleaned_jd:
        return 0.0
    jd = {a for a, n in area_scores(cleaned_jd).items() if n}
    terms = [t for a in jd for t in AREAS[a] if f" {t} " in f" {cleaned_jd} "]
    if not terms:
        return 0.0
    return 100 * sum(f" {t} " in f" {cleaned_resume} " for t in set(terms)) / len(set(terms))


def main() -> None:
    st.set_page_config(page_title="Resume screening", layout="wide")
    st.title("Resume screening")
    st.caption("Scores skills mentioned in the text, not names, photos or formatting.")
    bundle = load_model()
    if bundle is None:
        st.warning("No trained model found. Run `python -m screening.evaluate <dataset.csv>` first.")
    jd = st.text_area("Job description (optional, used for ranking)")
    files = st.file_uploader("Resumes (PDF)", type="pdf", accept_multiple_files=True)
    if not files:
        return
    cjd, rows = clean(jd), []
    for f in files:
        text = clean(pdf_text(f))
        scores = area_scores(text)
        row = {"Resume": f.name, "Match %": round(match_score(text, cjd), 1),
               "Suggested role": recommend(scores) or "Not enough relevant content", **scores}
        if bundle:
            pipe = bundle["pipeline"]
            row["Predicted category"] = bundle["labels"][int(pipe.predict([text])[0])]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("Match %", ascending=False)
    lead = ["Resume", "Match %", "Predicted category", "Suggested role"]
    st.dataframe(df[[c for c in lead if c in df] + list(AREAS)], use_container_width=True)
    pick = st.selectbox("Skill breakdown", df["Resume"])
    st.bar_chart(df.set_index("Resume").loc[pick, list(AREAS)])


if __name__ == "__main__":
    main()
