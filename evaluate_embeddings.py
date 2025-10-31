# -*- coding: utf-8 -*-
"""
CENG442 - Assignment 1
Simple comparison of Word2Vec and FastText models
Author: Semih Mert (22050171003)
"""

from gensim.models import Word2Vec, FastText
import pandas as pd
from numpy import dot
from numpy.linalg import norm

def cos(a, b):
    return float(dot(a, b) / (norm(a) * norm(b)))

w2v = Word2Vec.load("embeddings/word2vec.model")
ft = FastText.load("embeddings/fasttext.model")

seed_words = ["yaxşı", "pis", "çox", "bahalı", "ucuz", "mükəmməl", "<PRICE>", "<RATING_POS>"]
syn_pairs = [("yaxşı", "əla"), ("bahalı", "qiymətli"), ("ucuz", "sərfəli")]
ant_pairs = [("yaxşı", "pis"), ("bahalı", "ucuz")]

def lexical_coverage(model, tokens):
    vocab = model.wv.key_to_index
    return sum(1 for t in tokens if t in vocab) / max(1, len(tokens))

files = [
    "outputs/labeled-sentiment_2col.xlsx",
    "outputs/test__1__2col.xlsx",
    "outputs/train__3__2col.xlsx",
    "outputs/train-00000-of-00001_2col.xlsx",
    "outputs/merged_dataset_CSV__1__2col.xlsx",
]

def get_tokens(f):
    df = pd.read_excel(f, usecols=["cleaned_text"])
    return [t for row in df["cleaned_text"].astype(str) for t in row.split()]

print("== Lexical Coverage ==")
for f in files:
    toks = get_tokens(f)
    cov_w2v = lexical_coverage(w2v, toks)
    cov_ft = lexical_coverage(ft, toks)
    print(f"{f}: Word2Vec={cov_w2v:.3f}, FastText={cov_ft:.3f}")

def pair_sim(model, pairs):
    vals = []
    for a, b in pairs:
        try:
            vals.append(model.wv.similarity(a, b))
        except KeyError:
            pass
    return sum(vals) / len(vals) if vals else float("nan")

syn_w2v = pair_sim(w2v, syn_pairs)
syn_ft = pair_sim(ft, syn_pairs)
ant_w2v = pair_sim(w2v, ant_pairs)
ant_ft = pair_sim(ft, ant_pairs)

print("\\n== Pair Similarities ==")
print(f"Synonyms: Word2Vec={syn_w2v:.3f}, FastText={syn_ft:.3f}")
print(f"Antonyms: Word2Vec={ant_w2v:.3f}, FastText={ant_ft:.3f}")
print(f"Separation (Syn - Ant): Word2Vec={(syn_w2v - ant_w2v):.3f}, FastText={(syn_ft - ant_ft):.3f}")

def neighbors(model, word, k=5):
    try:
        return [w for w, _ in model.wv.most_similar(word, topn=k)]
    except KeyError:
        return []

print("\\n== Nearest Neighbors ==")
for w in seed_words:
    print(f"Word2Vec NN for '{w}':", neighbors(w2v, w))
    print(f"FastText NN for '{w}':", neighbors(ft, w))
    print("-" * 50)

print("\\nDone.")
