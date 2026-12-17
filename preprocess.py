

import os
import string
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


LABEL_NAMES = {0: "Ham", 1: "Spam", 2: "Phishing"}
LABEL_MAP = {
    "ham": 0,
    "spam": 1,
    "smishing": 2,
    "phishing": 2,
}


def ensure_nltk_resources() -> None:
    
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


# Ensure NLTK resources are available when the module is imported,
# then load the English stopword set once for reuse.
ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def clean_text(text: str) -> str:
    """
    Clean a single SMS message for feature extraction:
    1. Convert to lowercase
    2. Remove punctuation
    3. Tokenize with NLTK
    4. Remove English stop words
    5. Rejoin tokens into a single space-separated string
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation
    text = text.translate(PUNCTUATION_TABLE)

    # 3. Tokenize with NLTK
    tokens = word_tokenize(text)

    # 4. Remove stop words and blank tokens
    cleaned_tokens = [
        token for token in tokens if token not in STOP_WORDS and token.strip()
    ]

    return " ".join(cleaned_tokens)


def _read_single_csv(csv_path: str, encoding: str = "utf-8") -> pd.DataFrame:
    """Read a CSV and standardize columns to ['label', 'text']."""
    df = pd.read_csv(csv_path, encoding=encoding)

    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    elif "LABEL" in df.columns and "TEXT" in df.columns:
        df = df[["LABEL", "TEXT"]].rename(columns={"LABEL": "label", "TEXT": "text"})
    elif "label" in df.columns and "text" in df.columns:
        df = df[["label", "text"]]
    else:
        raise ValueError(f"Unsupported columns in {csv_path}: {df.columns.tolist()}")

    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()

    # Normalize 'smishing' -> 'phishing'
    df["label"] = df["label"].replace({"smishing": "phishing"})
    df = df[df["label"].isin(["ham", "spam", "phishing"])].copy()
    return df


def load_dataset(
    spam_csv: str = "spam.csv",
    phishing_csv: str = "phishing.csv",
) -> pd.DataFrame:
    """
    Load and merge the SMS Spam Collection (spam.csv, latin-1) and the
    SMS Phishing Dataset (phishing.csv), drop missing values and duplicate
    messages, and encode labels:
        ham      -> 0
        spam     -> 1
        phishing -> 2
    phishing.csv is placed first before deduplicating on 'text' so specific
    phishing/smishing annotations take precedence over generic spam labels.
    """
    frames = []
    if os.path.exists(phishing_csv):
        frames.append(_read_single_csv(phishing_csv, encoding="utf-8"))
    if os.path.exists(spam_csv):
        frames.append(_read_single_csv(spam_csv, encoding="latin-1"))

    if not frames:
        raise FileNotFoundError("Neither spam.csv nor phishing.csv was found.")

    df = pd.concat(frames, ignore_index=True)

    # Drop duplicate messages (keep first so phishing.csv labels take priority)
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    # Map to integer targets: ham=0, spam=1, phishing=2
    df["target"] = df["label"].map(LABEL_MAP).astype(int)

    # Apply the shared cleaning function
    df["clean_text"] = df["text"].apply(clean_text)

    return df
