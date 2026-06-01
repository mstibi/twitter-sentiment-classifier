import argparse
import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

from preprocessing import clean_text


TRAIN_PATH = "data/twitter_training.csv"
VALIDATION_PATH = "data/twitter_validation.csv"
RESULTS_PATH = "models/model_results.csv"
MODELS_DIR = "models"
CACHE_DIR = os.path.join(MODELS_DIR, "cache")
TRAIN_CACHE_PATH = os.path.join(CACHE_DIR, "train_df.pkl")
VAL_CACHE_PATH = os.path.join(CACHE_DIR, "val_df.pkl")
PREPROCESS_VERSION = "2026-05-27-v3"
DROP_OVERLAP = True
RANDOM_STATE = 42


def load_dataset(path):
    df = pd.read_csv(path, header=None)

    # Dataset columns:
    # 0 = ID, 1 = Entity, 2 = Sentiment, 3 = Text
    df = df[[1, 2, 3]]
    df.columns = ["entity", "sentiment", "text"]

    # Keep only real sentiment classes
    df = df[df["sentiment"] != "Irrelevant"]

    df = df.dropna()
    df["entity"] = df["entity"].astype(str)
    df["text_raw"] = df["text"].astype(str)
    df["text"] = df["text_raw"].apply(clean_text)
    df["entity_clean"] = df["entity"].str.lower().str.strip()
    df["entity_clean"] = df["entity_clean"].str.replace(r"[^a-z0-9\s_]", " ", regex=True)
    df["entity_clean"] = df["entity_clean"].str.replace(r"\s+", " ", regex=True).str.strip()

    df = df[df["text"].str.strip() != ""]

    return df


def get_file_signature(path):
    stat = os.stat(path)
    return {
        "path": path,
        "mtime": stat.st_mtime,
        "size": stat.st_size,
        "preprocess_version": PREPROCESS_VERSION,
    }


def load_cached_dataset(source_path, cache_path):
    signature = get_file_signature(source_path)

    if os.path.exists(cache_path):
        cached = joblib.load(cache_path)
        if cached.get("signature") == signature:
            return cached.get("data"), True

    df = load_dataset(source_path)
    os.makedirs(CACHE_DIR, exist_ok=True)
    joblib.dump({"signature": signature, "data": df}, cache_path)
    return df, False


def build_candidates():
    """
    Returns a list of candidate configs for per-type best selection.
    Each model type is evaluated on the validation set, and the best is saved.
    """
    tfidf_word_params = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2],
        "tfidf__max_df": [0.9],
        "tfidf__max_features": [20000, 40000],
        "tfidf__sublinear_tf": [True, False],
    }

    tfidf_char_params = {
        "tfidf__analyzer": ["char_wb"],
        "tfidf__ngram_range": [(3, 5)],
        "tfidf__min_df": [2],
        "tfidf__max_df": [0.95],
        "tfidf__max_features": [20000],
        "tfidf__sublinear_tf": [True],
    }

    tfidf_tree_params = {
        "tfidf__ngram_range": [(1, 1)],
        "tfidf__min_df": [2],
        "tfidf__max_df": [0.9],
        "tfidf__max_features": [30000],
        "tfidf__sublinear_tf": [True],
    }

    tfidf_svd_params = {
        "tfidf__ngram_range": [(1, 1)],
        "tfidf__min_df": [2],
        "tfidf__max_df": [0.9],
        "tfidf__max_features": [20000],
        "tfidf__sublinear_tf": [True],
    }

    svd_params = {
        "svd__n_components": [25, 50, 75],
    }

    def build_linear_configs(classifier_params):
        configs = []
        for params in ParameterGrid({**tfidf_word_params, **classifier_params}):
            configs.append({"params": params, "feature_type": "word"})
        for params in ParameterGrid({**tfidf_char_params, **classifier_params}):
            configs.append({"params": params, "feature_type": "char"})
        return configs

    def build_tree_configs(classifier_params):
        return [
            {"params": params, "feature_type": "word"}
            for params in ParameterGrid({**tfidf_tree_params, **classifier_params})
        ]

    def build_svd_tree_configs(classifier_params):
        return [
            {"params": params, "feature_type": "svd"}
            for params in ParameterGrid({**tfidf_svd_params, **svd_params, **classifier_params})
        ]

    candidates = [
        {
            "name": "Logistic Regression",
            "key": "logreg",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                )),
            ]),
            "param_configs": build_linear_configs({"classifier__C": [0.1, 0.5, 1.0, 2.0, 4.0]}),
        },
        {
            "name": "Linear SVM",
            "key": "svm",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", CalibratedClassifierCV(
                    LinearSVC(class_weight="balanced", random_state=RANDOM_STATE),
                    cv=3,
                    method="sigmoid",
                )),
            ]),
            "param_configs": build_linear_configs({"classifier__estimator__C": [0.1, 0.5, 1.0, 2.0, 4.0]}),
        },
        {
            "name": "Random Forest",
            "key": "rf",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", RandomForestClassifier(
                    n_jobs=-1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
            "param_configs": build_tree_configs({
                "classifier__n_estimators": [400],
                "classifier__max_depth": [20, 30],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__max_features": ["sqrt"],
            }),
        },
        {
            "name": "Random Forest (SVD)",
            "key": "rf_svd",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("svd", TruncatedSVD(random_state=RANDOM_STATE)),
                ("classifier", RandomForestClassifier(
                    n_jobs=-1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
            "param_configs": build_svd_tree_configs({
                "classifier__n_estimators": [200],
                "classifier__max_depth": [6, 8, 10],
                "classifier__min_samples_split": [20, 30],
                "classifier__min_samples_leaf": [10, 20],
                "classifier__max_features": [0.3, 0.5],
                "classifier__bootstrap": [True],
                "classifier__max_samples": [0.6, 0.8],
            }),
        },
        {
            "name": "Extra Trees",
            "key": "extra_trees",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", ExtraTreesClassifier(
                    n_jobs=-1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )),
            ]),
            "param_configs": build_tree_configs({
                "classifier__n_estimators": [400],
                "classifier__max_depth": [20, 30],
                "classifier__min_samples_split": [2, 5],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__max_features": ["sqrt"],
            }),
        },
    ]

    if LGBMClassifier is not None:
        candidates.append({
            "name": "LightGBM",
            "key": "lgbm",
            "pipeline": Pipeline([
                ("tfidf", TfidfVectorizer()),
                ("classifier", LGBMClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                )),
            ]),
            "param_configs": build_tree_configs({
                "classifier__n_estimators": [300],
                "classifier__learning_rate": [0.1],
                "classifier__num_leaves": [31, 63],
                "classifier__max_depth": [-1, 20],
                "classifier__subsample": [0.8],
                "classifier__colsample_bytree": [0.8],
            }),
        })

    return candidates


def evaluate_model(model, X_train, y_train, X_val, y_val):
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_pred)
    val_accuracy = accuracy_score(y_val, val_pred)
    train_f1 = f1_score(y_train, train_pred, average="macro")
    val_f1 = f1_score(y_val, val_pred, average="macro")

    return train_accuracy, train_f1, val_accuracy, val_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Train sentiment models.")
    parser.add_argument(
        "--only",
        help="Comma-separated model keys to run (e.g., lgbm_svd,lgbm).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    only_keys = None
    if args.only:
        only_keys = {key.strip() for key in args.only.split(",") if key.strip()}
        if not only_keys:
            only_keys = None

    print("Loading dataset...")

    train_df, train_cached = load_cached_dataset(TRAIN_PATH, TRAIN_CACHE_PATH)
    val_df, val_cached = load_cached_dataset(VALIDATION_PATH, VAL_CACHE_PATH)

    if train_cached:
        print("Loaded cached training dataset.")
    if val_cached:
        print("Loaded cached validation dataset.")

    print("Training dataset shape:", train_df.shape)
    print("Validation dataset shape:", val_df.shape)

    train_dupes = train_df.duplicated(subset=["text"]).sum()
    val_dupes = val_df.duplicated(subset=["text"]).sum()
    print(f"\nDuplicate texts (train): {train_dupes}")
    print(f"Duplicate texts (validation): {val_dupes}")

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    overlap_texts = train_texts.intersection(val_texts)
    overlap_count = len(overlap_texts)
    overlap_pct = (overlap_count / len(val_df)) * 100 if len(val_df) else 0
    print(f"\nOverlap between train/validation: {overlap_count} texts ({overlap_pct:.2f}%)")

    if DROP_OVERLAP and overlap_count:
        train_df = train_df[~train_df["text"].isin(overlap_texts)].copy()
        print(f"Dropped {overlap_count} overlapping texts from TRAIN (not validation).")
        print("Train dataset shape (after drop):", train_df.shape)
        print("Validation dataset shape (unchanged):", val_df.shape)

    before = len(train_df)
    train_df = train_df.drop_duplicates(subset=["text"]).copy()
    print(f"Removed {before - len(train_df)} internal train duplicates.")

    val_texts_lower = val_df["text_raw"].str.lower()
    val_has_entity = [
        bool(entity) and entity in text
        for text, entity in zip(val_texts_lower, val_df["entity_clean"])
    ]
    val_generic_df = val_df[~pd.Series(val_has_entity, index=val_df.index)].copy()

    print("\nSentiment classes (train):")
    print(train_df["sentiment"].value_counts())

    print("\nSentiment classes (validation):")
    print(val_df["sentiment"].value_counts())

    print("\nSentiment classes (validation, generic-only):")
    print(val_generic_df["sentiment"].value_counts())

    X_train = train_df["text"]
    y_train = train_df["sentiment"]
    X_val = val_df["text"]
    y_val = val_df["sentiment"]

    train_texts_set = set(X_train)
    val_texts_set = set(X_val)

    print("\nSample train texts:")
    print(X_train.head(3).tolist())
    print("\nSample val texts:")
    print(X_val.head(3).tolist())
    print(f"\nX_train == X_val? {train_texts_set == val_texts_set}")
    print(f"Val texts in train: {sum(text in train_texts_set for text in X_val)}")

    print(f"\nTraining samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    candidates = build_candidates()
    if only_keys:
        candidates = [candidate for candidate in candidates if candidate["key"] in only_keys]
        found_keys = {candidate["key"] for candidate in candidates}
        missing_keys = sorted(only_keys - found_keys)
        if missing_keys:
            print(f"Warning: unknown model keys: {missing_keys}")
        if not candidates:
            print("No candidates selected; exiting.")
            return
    results = []

    for candidate in candidates:
        model_name = candidate["name"]
        model_key = candidate["key"]
        base_pipeline = candidate["pipeline"]
        param_configs = candidate["param_configs"]

        print(f"\n{'='*60}")
        print(f"Searching best params: {model_name}")
        print(f"{'='*60}")

        best_params = None
        best_val_f1 = -1
        best_val_accuracy = -1
        best_feature_type = None

        for config in param_configs:
            params = config["params"]
            feature_type = config["feature_type"]

            pipeline = clone(base_pipeline)
            pipeline.set_params(**params)
            pipeline.fit(X_train, y_train)

            val_pred = pipeline.predict(X_val)
            val_accuracy = accuracy_score(y_val, val_pred)
            val_f1 = f1_score(y_val, val_pred, average="macro")
            tfidf = pipeline.named_steps.get("tfidf")
            feature_count = len(tfidf.vocabulary_) if hasattr(tfidf, "vocabulary_") else "N/A"
            print(f"  Val F1: {val_f1:.4f} | TF-IDF features: {feature_count}")

            if (val_f1 > best_val_f1) or (val_f1 == best_val_f1 and val_accuracy > best_val_accuracy):
                best_val_f1 = val_f1
                best_val_accuracy = val_accuracy
                best_params = params
                best_feature_type = feature_type

        if best_params is None:
            print(f"No model trained for {model_name} — skipping.")
            continue

        best_model = clone(base_pipeline)
        best_model.set_params(**best_params)
        best_model.fit(X_train, y_train)

        train_accuracy, train_f1, val_accuracy, val_f1 = evaluate_model(
            best_model, X_train, y_train, X_val, y_val
        )

        generic_accuracy = None
        generic_f1 = None
        if len(val_generic_df) > 0:
            generic_pred = best_model.predict(val_generic_df["text"])
            generic_accuracy = accuracy_score(val_generic_df["sentiment"], generic_pred)
            generic_f1 = f1_score(val_generic_df["sentiment"], generic_pred, average="macro")

        print(f"\nBest params: {best_params}")
        print(f"Best feature type: {best_feature_type}")
        print(f"Train accuracy: {train_accuracy:.4f}")
        print(f"Train f1_macro: {train_f1:.4f}")
        print(f"Val accuracy:   {val_accuracy:.4f}")
        print(f"Val f1_macro:   {val_f1:.4f}")
        if generic_accuracy is not None:
            print(f"Generic-only val accuracy: {generic_accuracy:.4f}")
        if generic_f1 is not None:
            print(f"Generic-only val f1_macro: {generic_f1:.4f}")
        print("\nValidation report:")
        print(classification_report(y_val, best_model.predict(X_val)))

        os.makedirs(MODELS_DIR, exist_ok=True)
        model_path = os.path.join(MODELS_DIR, f"sentiment_model_{model_key}.pkl")
        joblib.dump(best_model, model_path)
        print(f"Saved best {model_name} to: {model_path}")

        results.append({
            "model": model_name,
            "model_key": model_key,
            "model_path": model_path,
            "feature_type": best_feature_type,
            "train_accuracy": train_accuracy,
            "train_f1_macro": train_f1,
            "val_accuracy": val_accuracy,
            "val_f1_macro": val_f1,
            "generic_val_accuracy": generic_accuracy,
            "generic_val_f1_macro": generic_f1,
            "generic_val_size": len(val_generic_df),
            "best_params": str(best_params),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()