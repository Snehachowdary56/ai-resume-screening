"""Skill-area scoring and role recommendation (from the original Streamlit app, with fixes).

Each skill area has key terms; a resume scores 1 point per term it mentions. Terms are matched as whole words
(the original matched substrings, so 'r programming' or 'ann' could match inside other words).
"""
from __future__ import annotations

import re

AREAS = {
    "Data science": ["algorithm", "analytics", "hadoop", "machine learning", "data mining", "python", "statistics",
                     "data", "statistical analysis", "data wrangling", "algebra", "probability", "visualization"],
    "Programming": ["python", "r programming", "sql", "c++", "scala", "julia", "tableau", "javascript", "powerbi",
                    "code", "coding"],
    "Experience": ["project", "years", "company", "excellency", "promotion", "award", "outsourcing", "work in progress"],
    "Management skill": ["administration", "budget", "cost", "direction", "feasibility analysis", "finance", "leader",
                         "leadership", "management", "milestones", "planning", "problem", "project", "risk",
                         "schedule", "stakeholders", "english"],
    "Data analytics": ["api", "big data", "clustering", "code", "coding", "data", "database", "data mining",
                       "data science", "deep learning", "hadoop", "hypothesis test", "machine learning", "dbms",
                       "modeling", "nlp", "predictive", "text mining", "visualization"],
    "Statistics": ["parameter", "variable", "ordinal", "ratio", "nominal", "interval", "descriptive", "inferential",
                   "linear", "correlations", "probability", "regression", "mean", "variance", "standard deviation"],
    "Machine learning": ["supervised learning", "unsupervised learning", "ann", "artificial neural network",
                         "overfitting", "computer vision", "natural language processing", "database"],
    "Data analyst": ["data collection", "data cleaning", "data processing", "interpreting data", "streamlining data",
                     "visualizing data", "statistics", "tableau", "tables", "analytical"],
    "Software": ["django", "cloud", "gcp", "aws", "javascript", "react", "redux", "es6", "node js", "typescript",
                 "html", "css", "ui", "ci cd"],
    "Web skill": ["web design", "branding", "graphic design", "seo", "marketing", "logo design", "video editing", "es6",
                  "node js", "typescript", "html css", "ci cd"],
    "Personal skill": ["leadership", "team work", "integrity", "public speaking", "team leadership", "problem solving",
                       "loyalty", "quality", "performance improvement", "six sigma", "quality circles", "quality tools",
                       "process improvement", "capability analysis", "control"],
    "Sales & marketing": ["retail", "manufacture", "corporate", "goods sale", "consumer", "package", "fmcg", "account",
                          "management", "lead generation", "cold calling", "customer service", "inside sales", "sales",
                          "promotion"],
    "Business development": ["communication", "sales process", "solution selling", "crm", "sales management",
                             "sales operations", "marketing strategy", "direct sales", "trends", "b2b", "saas",
                             "business development"],
    "Graphic": ["brand identity", "editorial design", "design", "branding", "logo design", "letterhead design",
                "business card design", "brand strategy", "stationery design", "graphic design"],
    "Content skill": ["editing", "creativity", "content idea", "problem solving", "writer", "content thinker",
                      "copy editor", "researchers", "public speaking", "online marketing"],
    "Finance": ["financial reporting", "budgeting", "forecasting", "analytical thinking", "financial planning",
                "payroll tax", "accounting", "productivity", "reporting costs", "balance sheet", "financial statements"],
    "Health/Medical": ["surgery", "laparoscopy", "intensive care", "pain management", "cardiology", "patient",
                       "hospital", "healthcare", "doctor", "medicine"],
}

ROLES = [  # role, {area: minimum score}
    ("Data Scientist", {"Data science": 2, "Programming": 1, "Statistics": 1, "Machine learning": 1, "Data analytics": 1}),
    ("Data Analyst", {"Data analytics": 2, "Statistics": 1, "Data analyst": 1, "Data science": 1}),
    ("Software Engineer", {"Programming": 2, "Software": 1, "Experience": 1}),
    ("Account Executive", {"Sales & marketing": 2, "Personal skill": 1, "Management skill": 1, "Experience": 1}),
    ("Sales Executive", {"Sales & marketing": 2, "Business development": 1, "Management skill": 1}),
    ("Content Creator", {"Content skill": 2, "Graphic": 1, "Personal skill": 1}),
    ("Web and Graphic Designer", {"Web skill": 2, "Graphic": 1, "Personal skill": 1}),
]
_PATTERNS = {a: [re.compile(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])") for t in terms] for a, terms in AREAS.items()}


def area_scores(cleaned: str) -> dict[str, int]:
    return {a: sum(1 for p in pats if p.search(cleaned)) for a, pats in _PATTERNS.items()}


def recommend(scores: dict[str, int], min_total: int = 15) -> str | None:
    """The first role whose minimum scores are all met, if the resume has enough relevant content overall."""
    if sum(scores.values()) < min_total:
        return None
    for role, mins in ROLES:
        if all(scores.get(a, 0) >= m for a, m in mins.items()):
            return role
    return None
