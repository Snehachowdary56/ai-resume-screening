"""Resume text cleaning, kept identical for training and for the app."""
import re
import string

URL = re.compile(r"http\S+")
PUNCT = re.compile("[%s]" % re.escape(string.punctuation))


def clean(text: str) -> str:
    text = URL.sub(" ", str(text))
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    text = PUNCT.sub(" ", text.lower())
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
