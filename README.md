CENG442 - Assignment 1
Azerbaijani Text Preprocessing + Word Embeddings

Student: Semih Mert (SemihMert_22050171003)
Repository: ceng442-assignment1-SemihMert


1) Data & Goal
This project prepares five Azerbaijani datasets for sentiment analysis and trains Word2Vec and FastText embeddings on the cleaned text. The main emphasis is on a reproducible preprocessing pipeline rather than on building the best possible models. All three sentiment polarities are preserved using numeric values: Negative=0.0, Neutral=0.5, Positive=1.0.

Datasets used (provided):
- labeled-sentiment.xlsx (3-class)
- test__1_.xlsx (binary)
- train__3_.xlsx (binary)
- train-00000-of-00001.xlsx (3-class)
- merged_dataset_CSV__1_.xlsx (binary)

Files are located in `datasets/Excels/`.


2) Preprocessing & Cleaning (summary)
The pipeline performs Azerbaijani-aware normalization with the following main steps:
- Unicode normalisation and Azerbaijani lowercase handling (İ→i, I→ı).
- Replace URLs → `URL`, emails → `EMAIL`, phone numbers → `PHONE`, mentions → `USER`.
- Map emojis to `EMO_POS` / `EMO_NEG` tokens.
- Replace sequences of digits with `<NUM>` token.
- Collapse repeated characters: sequences of 3+ identical letters reduced to 2.
- Remove non-Azerbaijani punctuation; keep letters including `ə ğ ı ö ü ç ş` and `x q`.
- Remove single letters except `o` and `e`.
- Domain-aware normalization for `reviews` (replace prices and star counts with `<PRICE>`, `<STARS_n>`, rating tokens).

Example (before → after):
```
"Bu məhsul cooool!!! 5 ulduz, 20 AZN. @seller 😂" 
→ "bu məhsul coool EMO_POS <STARS_5> <NUM> azn USER"
```

Duplicates and empty lines are dropped. Final per-dataset outputs are two-column Excel files:
`cleaned_text | sentiment_value`.


3) Mini Challenges implemented
- **Hashtag handling:** `#SomeTag` keeps the tag text and splits camelCase where possible.
- **Emoji mapping:** small emoji dictionary maps common emojis to POS/NEG tokens.
- **Negation scope:** negators (`yox`, `deyil`, `heç`, ...) mark the next 3 tokens with `_NEG` suffix.
- **Small deasciify map:** simple slang map (e.g., `yaxsi` → `yaxşı`) applied to common tokens.
These are small, reproducible additions rather than full NLP pipelines.


4) Domain-aware additions
A simple 4-class domain detection (`news`, `social`, `reviews`, `general`) is applied using keyword/emoji hints. For `reviews`, price expressions and star ratings are normalized into special tokens to help downstream embedding learning. Every line in `corpus_all.txt` is prepended with a domain token: `domnews`, `domsocial`, `domreviews`, or `domgeneral`.


5) Embedding training
Word2Vec and FastText are trained on the combined cleaned texts from all datasets. Settings used (default in code):
- vector_size=300, window=5, min_count=3, sg=1, epochs=10
FastText uses subword params min_n=3, max_n=6.

Saved models:
- `embeddings/word2vec.model`
- `embeddings/fasttext.model`

A short evaluation script (included in the project) computes lexical coverage, synonym/antonym similarities and shows nearest neighbors for selected seeds.


6) Reproducibility
Requirements are in `requirements.txt`. The main script is `pipeline.py` and can be run from the project root after installing dependencies:

```bash
pip install -r requirements.txt
python pipeline.py
```

Outputs are produced into `outputs/`, `corpus_all.txt`, and `embeddings/` directories. The processing is deterministic except for the embedding training which depends on random seed inside gensim (can be fixed by setting seeds if needed).


7) Conclusions & next steps
- FastText usually provides better coverage for rare or misspelled tokens due to subword modeling. Word2Vec can be slightly cleaner for frequent correct tokens.
- Suggested next steps: small lemmatizer/normalizer, domain-specific embedding experiments, and parameter grid for embedding hyperparameters.
# ceng442-assignment1-SemihMert
