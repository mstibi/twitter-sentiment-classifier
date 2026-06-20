# Twitter Sentiment Classifier

A Streamlit app that classifies a tweet, comment, or review as **Positive**, **Negative**, or **Neutral** using models trained on Twitter data.

## How It Works

1. You enter text
2. The app cleans it (links, mentions, stopwords, etc.)
3. A trained model predicts sentiment
4. You see the label and (when available) confidence

## TweetClaw Export Upload

The app can also batch-analyze a reviewed TweetClaw export in JSON, JSONL,
NDJSON, or CSV format. Upload the export in the TweetClaw section, and the app
will read common tweet fields such as `text`, `author`, `created_at`, `url`,
and `id`, then score every tweet with the selected model.

Use only exports that are approved for local analysis. Do not include API keys,
cookies, direct messages, private account data, or unpublished drafts. The app
keeps analysis local and lets you download the batch sentiment results as CSV.

## Project Structure

```
├── app.py                 # Streamlit app
├── train_model.py         # Training script (multiple model candidates)
├── preprocessing.py       # Text cleaning
├── data/
│   ├── twitter_training.csv
│   └── twitter_validation.csv
└── models/
    ├── sentiment_model_<key>.pkl
    ├── model_results.csv
    └── cache/
        ├── train_df.pkl
        └── val_df.pkl
```

## Setup

### 1) Install dependencies

```bash
pip install scikit-learn pandas streamlit joblib
```

Optional (for LightGBM):

```bash
pip install lightgbm
```

### 2) Train models

Full run (all candidates):

```bash
python train_model.py
```

Single model (faster):

```bash
python train_model.py --only rf
```

Available model keys:

- logreg
- svm
- rf
- rf_svd
- extra_trees
- lgbm (only if `lightgbm` is installed)

Notes:

- Models are saved as `models/sentiment_model_<key>.pkl`.
- `models/model_results.csv` is **overwritten on every run** with the results from that run.
- Preprocessed data is cached in `models/cache/`. If you change preprocessing or data files, delete the cache to force a rebuild.

### 3) Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## App Behavior

- The model dropdown shows all `.pkl` files found in `models/`.
- Metrics are shown only when a matching row exists in `model_results.csv`.
- Long inputs (over ~500 chars) trigger a warning because training was done on short tweets.

## Requirements

- Python 3.8+
- `data/` must include `twitter_training.csv` and `twitter_validation.csv`
