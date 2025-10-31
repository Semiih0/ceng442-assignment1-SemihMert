# -*- coding: utf-8 -*-
"""
CENG442 - Assignment 1
Azerbaijani Text Preprocessing + Word Embeddings
Author: Semih Mert (22050171003)
"""

import re, html, unicodedata
import pandas as pd
from pathlib import Path
from gensim.models import Word2Vec, FastText

# Optional fix_text
try:
    from ftfy import fix_text
except:
    def fix_text(x): return x


# ---------- helper: lowercasing for Azerbaijani ----------
def lower_az(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("İ", "i").replace("I", "ı")
    return s.lower()


# ---------- regex patterns ----------
HTML_TAG = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
PHONE_RE = re.compile(r"\+?\d[\d\-\s\(\)]{6,}\d")
USER_RE = re.compile(r"@\w+")
MULTI_SPACE = re.compile(r"\s+")
REPEAT_RE = re.compile(r"(.)\1{2,}")

# emojis and slang
EMO_MAP = {"🙂":"EMO_POS","😀":"EMO_POS","😍":"EMO_POS","😊":"EMO_POS","👍":"EMO_POS",
           "☹":"EMO_NEG","🙁":"EMO_NEG","😠":"EMO_NEG","😡":"EMO_NEG","👎":"EMO_NEG"}
SLANG = {"slm":"salam","tmm":"tamam","sagol":"sağol","cox":"çox","yaxsi":"yaxşı"}
NEGATORS = {"yox","deyil","heç","qətiyyən","yoxdur"}


# ---------- domain hints ----------
NEWS_HINTS = re.compile(r"\b(apa|trend|azertac|reuters|bloomberg|dha|aa)\b", re.I)
SOCIAL_HINTS = re.compile(r"\b(rt)\b|@|#|(?:😂|😍|😊|👍|👎|😡|🙂)")
REV_HINTS = re.compile(r"\b(azn|manat|qiymət|aldım|ulduz|çox yaxşı|çox pis)\b", re.I)
PRICE_RE = re.compile(r"\b\d+\s*(azn|manat)\b", re.I)
STARS_RE = re.compile(r"\b([1-5])\s*ulduz\b", re.I)
POS_RATE = re.compile(r"\bçox yaxşı\b")
NEG_RATE = re.compile(r"\bçox pis\b")


def detect_domain(s):
    s = s.lower()
    if NEWS_HINTS.search(s): return "news"
    if SOCIAL_HINTS.search(s): return "social"
    if REV_HINTS.search(s): return "reviews"
    return "general"


def domain_specific_normalize(text, dom):
    s = text
    if dom == "reviews":
        s = PRICE_RE.sub(" <PRICE> ", s)
        s = STARS_RE.sub(lambda m: f" <STARS_{m.group(1)}> ", s)
        s = POS_RATE.sub(" <RATING_POS> ", s)
        s = NEG_RATE.sub(" <RATING_NEG> ", s)
    return " ".join(s.split())


# ---------- text normalization ----------
def normalize_text_az(s):
    if not isinstance(s, str): return ""
    for emo, tag in EMO_MAP.items():
        s = s.replace(emo, f" {tag} ")
    s = fix_text(s)
    s = html.unescape(s)
    s = HTML_TAG.sub(" ", s)
    s = URL_RE.sub(" URL ", s)
    s = EMAIL_RE.sub(" EMAIL ", s)
    s = PHONE_RE.sub(" PHONE ", s)
    s = USER_RE.sub(" USER ", s)
    s = re.sub(r"#([A-Za-z0-9_]+)", lambda m: " " + m.group(1) + " ", s)
    s = lower_az(s)
    s = re.sub(r"\d+", " <NUM> ", s)
    s = re.sub(r"[^\w\səğıöşüçƏĞIİÖŞÜÇxqXQ]", " ", s)
    s = MULTI_SPACE.sub(" ", s).strip()

    toks = s.split()
    norm, mark_neg = [], 0
    for t in toks:
        t = REPEAT_RE.sub(r"\1\1", t)
        t = SLANG.get(t, t)
        if t in NEGATORS:
            norm.append(t)
            mark_neg = 3
            continue
        if mark_neg > 0:
            norm.append(t + "_NEG")
            mark_neg -= 1
        else:
            norm.append(t)
    norm = [t for t in norm if not (len(t) == 1 and t not in {"o","e"})]
    return " ".join(norm).strip()


# ---------- sentiment mapping ----------
def map_sentiment(v, scheme):
    s = str(v).strip().lower()
    if scheme == "binary":
        return 1.0 if s in {"1","positive","pos","müsbət"} else 0.0
    if s in {"0","neg","negative","mənfi"}: return 0.0
    if s in {"0.5","neu","neutral","neytral"}: return 0.5
    if s in {"1","pos","positive","müsbət"}: return 1.0
    return None


# ---------- main processor ----------
def process_file(path, text_col, label_col, scheme, out_path):
    df = pd.read_excel(path)
    if text_col not in df.columns or label_col not in df.columns:
        print(f"Columns not found in {path}")
        return
    df = df.dropna(subset=[text_col])
    df = df.drop_duplicates(subset=[text_col])
    df["cleaned_text"] = df[text_col].apply(normalize_text_az)
    df["__domain__"] = df[text_col].apply(detect_domain)
    df["cleaned_text"] = df.apply(lambda r: domain_specific_normalize(r["cleaned_text"], r["__domain__"]), axis=1)
    df["sentiment_value"] = df[label_col].apply(lambda v: map_sentiment(v, scheme))
    df = df.dropna(subset=["sentiment_value"])
    out = df[["cleaned_text","sentiment_value"]]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_excel(out_path, index=False)
    print(f"Saved {out_path} -> {len(out)} rows")


# ---------- corpus creation ----------
def build_corpus(files, text_cols, out_txt="corpus_all.txt"):
    lines = []
    for f, col in zip(files, text_cols):
        df = pd.read_excel(f)
        for raw in df[col].dropna().astype(str):
            dom = detect_domain(raw)
            s = normalize_text_az(raw)
            s = re.sub(r"[^\w\səğıöşüçƏĞIİÖŞÜÇxqXQ]", " ", s).lower()
            s = " ".join(s.split())
            if s:
                lines.append(f"dom{dom} {s}")
    with open(out_txt, "w", encoding="utf-8") as w:
        for l in lines:
            w.write(l + "\n")
    print(f"Corpus written ({len(lines)} lines)")


# ---------- embeddings ----------
def train_embeddings(cleaned_files):
    sents = []
    for f in cleaned_files:
        df = pd.read_excel(f, usecols=["cleaned_text"])
        sents.extend(df["cleaned_text"].astype(str).str.split().tolist())

    Path("embeddings").mkdir(exist_ok=True)
    print("Training Word2Vec...")
    w2v = Word2Vec(sentences=sents, vector_size=300, window=5, min_count=3, sg=1, epochs=10)
    w2v.save("embeddings/word2vec.model")
    print("Training FastText...")
    ft = FastText(sentences=sents, vector_size=300, window=5, min_count=3, sg=1, min_n=3, max_n=6, epochs=10)
    ft.save("embeddings/fasttext.model")
    print("Embeddings saved.")


if __name__ == "__main__":
    base = Path("datasets/Excels")
    cfg = [
        (base/"labeled-sentiment.xlsx", "text", "sentiment", "tri", "outputs/labeled-sentiment_2col.xlsx"),
        (base/"test__1_.xlsx", "text", "label", "binary", "outputs/test__1__2col.xlsx"),
        (base/"train__3_.xlsx", "text", "label", "binary", "outputs/train__3__2col.xlsx"),
        (base/"train-00000-of-00001.xlsx", "text", "labels", "tri", "outputs/train-00000-of-00001_2col.xlsx"),
        (base/"merged_dataset_CSV__1_.xlsx", "text", "labels", "binary", "outputs/merged_dataset_CSV__1__2col.xlsx"),
    ]

    # 1) process and clean each dataset
    for f, tcol, lcol, scheme, out in cfg:
        process_file(f, tcol, lcol, scheme, out)

    # 2) build combined corpus
    build_corpus([c[0] for c in cfg], [c[1] for c in cfg], out_txt="corpus_all.txt")

    # 3) train embeddings
    cleaned_paths = [c[4] for c in cfg]
    train_embeddings(cleaned_paths)
