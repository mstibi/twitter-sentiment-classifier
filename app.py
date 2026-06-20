import os
import json
import joblib
import pandas as pd
import streamlit as st

from preprocessing import clean_text


RESULTS_PATH = "models/model_results.csv"
DEFAULT_MODEL_PATH = "models/sentiment_model.pkl"
MODELS_DIR = "models"

# Model was trained on short tweets — warn if input is much longer
MAX_RECOMMENDED_CHARS = 500

MODEL_NAME_MAP = {
    "logreg": "Logistic Regression",
    "svm": "Linear SVM",
    "rf": "Random Forest",
    "rf_svd": "Random Forest (SVD)",
    "extra_trees": "Extra Trees",
    "lgbm": "LightGBM",
}

EXCLUDED_MODEL_KEYS = {"lgbm_svd"}
TEXT_FIELDS = ("text", "tweet", "content", "body", "full_text")
AUTHOR_FIELDS = ("author", "username", "screen_name", "user")
TIME_FIELDS = ("created_at", "createdAt", "timestamp", "time", "date")
URL_FIELDS = ("url", "permalink", "link")
ID_FIELDS = ("id", "tweet_id", "tweetId")


st.set_page_config(
    page_title="Sentiment Classification",
    page_icon="💬",
    layout="centered"
)


@st.cache_resource
def load_model(model_path):
    if not model_path or not os.path.exists(model_path):
        return None
    with st.spinner("Loading model..."):
        return joblib.load(model_path)


def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    results_df = pd.read_csv(RESULTS_PATH)
    if "model_key" in results_df.columns:
        results_df = results_df[~results_df["model_key"].isin(EXCLUDED_MODEL_KEYS)].copy()
    return results_df


def get_model_display_name(model_path):
    filename = os.path.basename(model_path)
    if filename == os.path.basename(DEFAULT_MODEL_PATH):
        return None
    if filename.startswith("sentiment_model_") and filename.endswith(".pkl"):
        key = filename[len("sentiment_model_"):-4]
        if key in EXCLUDED_MODEL_KEYS:
            return None
        return MODEL_NAME_MAP.get(key, key)
    return filename


def list_model_files():
    if not os.path.isdir(MODELS_DIR):
        return []
    return [
        os.path.join(MODELS_DIR, filename)
        for filename in os.listdir(MODELS_DIR)
        if filename.endswith(".pkl")
    ]


def first_value(row, fields):
    lowered = {str(key).lower(): value for key, value in row.items()}
    for field in fields:
        value = row.get(field)
        if value is None:
            value = lowered.get(field.lower())
        if value is None or isinstance(value, (dict, list)) or pd.isna(value):
            continue
        text_value = str(value).strip()
        if text_value:
            return text_value
    return ""


def unwrap_record(value):
    if not isinstance(value, dict):
        return None
    for key in ("tweet", "post", "item", "record"):
        nested = value.get(key)
        if isinstance(nested, dict):
            merged = dict(nested)
            for parent_key in ("query", "keyword", "entity", "label"):
                if parent_key in value and parent_key not in merged:
                    merged[parent_key] = value[parent_key]
            return merged
    return value


def records_from_json(value):
    if isinstance(value, list):
        return [record for item in value if (record := unwrap_record(item))]
    if isinstance(value, dict):
        for key in ("tweets", "posts", "results", "items", "data", "records"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [record for item in nested if (record := unwrap_record(item))]
        record = unwrap_record(value)
        return [record] if record else []
    return []


def read_tweetclaw_records(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded_file).to_dict("records")

    text = uploaded_file.getvalue().decode("utf-8")
    try:
        return records_from_json(json.loads(text))
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL on line {line_number}: {error}") from error
            record = unwrap_record(value)
            if record:
                records.append(record)
        return records


def normalize_tweetclaw_records(records):
    rows = []
    for record in records:
        text = first_value(record, TEXT_FIELDS)
        if not text:
            continue
        rows.append({
            "Text": text,
            "Author": first_value(record, AUTHOR_FIELDS),
            "Created At": first_value(record, TIME_FIELDS),
            "URL": first_value(record, URL_FIELDS),
            "Source ID": first_value(record, ID_FIELDS),
        })
    return pd.DataFrame(rows)


def predict_text(model, text):
    cleaned_text = clean_text(text)
    if cleaned_text.strip() == "":
        return None

    prediction = model.predict([cleaned_text])[0]
    confidence = None

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([cleaned_text])[0]
        classes = list(model.classes_)
        if prediction in classes:
            confidence = proba[classes.index(prediction)]

    return {
        "prediction": prediction,
        "confidence": confidence,
        "cleaned_text": cleaned_text,
    }


def main():
    st.title("Sentiment Classification App")

    st.write(
        "This application classifies English text into sentiment categories "
        "using a machine learning model trained on Twitter data."
    )

    st.caption(
        "Note: The model was trained on English Twitter data, so it works best "
        "with short English text such as tweets, comments, or reviews."
    )

    results_df = load_results()
    selected_row = None
    model_entries = []
    missing_results = 0

    if results_df is not None and "model_path" in results_df.columns:
        for _, row in results_df.iterrows():
            model_path = row.get("model_path")
            if model_path and os.path.exists(model_path):
                model_entries.append({
                    "name": row.get("model"),
                    "path": model_path,
                    "row": row,
                })
            else:
                missing_results += 1

    for model_path in list_model_files():
        if not any(entry["path"] == model_path for entry in model_entries):
            display_name = get_model_display_name(model_path)
            if display_name is None:
                continue
            model_entries.append({
                "name": display_name,
                "path": model_path,
                "row": None,
            })

    if missing_results:
        st.caption(
            f"Hidden {missing_results} result(s) because the model file was not found on disk."
        )

    if model_entries:
        model_options = [entry["name"] for entry in model_entries]
        selected_name = st.selectbox("Choose a model", model_options)
        selected_entry = next(entry for entry in model_entries if entry["name"] == selected_name)
        selected_row = selected_entry["row"]
        model_path = selected_entry["path"]
    else:
        model_path = DEFAULT_MODEL_PATH

    model = load_model(model_path)

    if model is None:
        st.error("Model file not found. Please run train_model.py first.")
        return

    text = st.text_area(
        "Enter a tweet, comment, or review:",
        height=150,
        placeholder="Example: I really enjoyed this game, it was amazing!"
    )

    # Warn the user if the input is much longer than the training data
    if text and len(text) > MAX_RECOMMENDED_CHARS:
        st.warning(
            f"Your input is {len(text)} characters. The model was trained on short tweets "
            f"(typically under {MAX_RECOMMENDED_CHARS} characters), so accuracy may be lower for long text."
        )

    if st.button("Analyze Sentiment"):
        if text.strip() == "":
            st.warning("Please enter some text before analysis.")
        else:
            result = predict_text(model, text)

            if result is None:
                st.error(
                    "After preprocessing, no meaningful words remain in your input. "
                    "Try writing a longer or different sentence."
                )
                return

            prediction = result["prediction"]
            confidence = result["confidence"]

            st.subheader("Result")

            sentiment_display = {
                "Positive": ("✅ Positive", "success"),
                "Negative": ("❌ Negative", "error"),
                "Neutral":  ("➖ Neutral",  "info"),
            }

            label, display_type = sentiment_display.get(prediction, (f"⚠️ {prediction}", "warning"))

            if display_type == "success":
                st.success(f"Predicted sentiment: {label}")
            elif display_type == "error":
                st.error(f"Predicted sentiment: {label}")
            elif display_type == "info":
                st.info(f"Predicted sentiment: {label}")
            else:
                st.warning(f"Predicted sentiment: {label}")

            if confidence is not None:
                st.metric("Confidence", f"{confidence * 100:.1f}%")

                # Show all class probabilities as a bar chart if available
                if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
                    proba_df = pd.DataFrame({
                        "Sentiment": list(model.classes_),
                        "Probability": model.predict_proba([cleaned_text])[0],
                    }).sort_values("Probability", ascending=False)
                    st.bar_chart(proba_df.set_index("Sentiment"))
            else:
                st.warning("Confidence score is not available for this model.")

            with st.expander("Show preprocessed text"):
                st.write(result["cleaned_text"] if result["cleaned_text"] else "_[empty after preprocessing]_")

    st.divider()

    st.subheader("Batch Analyze TweetClaw Export")

    tweetclaw_file = st.file_uploader(
        "Upload a reviewed TweetClaw export",
        type=["json", "jsonl", "ndjson", "csv"]
    )

    if tweetclaw_file is not None:
        try:
            tweetclaw_rows = normalize_tweetclaw_records(
                read_tweetclaw_records(tweetclaw_file)
            )
        except (UnicodeDecodeError, ValueError) as error:
            st.error(f"Could not read TweetClaw export: {error}")
        else:
            if tweetclaw_rows.empty:
                st.warning("No tweet text found in the uploaded export.")
            else:
                results = []
                for _, row in tweetclaw_rows.iterrows():
                    result = predict_text(model, row["Text"])
                    if result is None:
                        continue
                    results.append({
                        **row.to_dict(),
                        "Prediction": result["prediction"],
                        "Confidence": (
                            round(result["confidence"] * 100, 1)
                            if result["confidence"] is not None
                            else None
                        ),
                        "Preprocessed Text": result["cleaned_text"],
                    })

                if results:
                    batch_df = pd.DataFrame(results)
                    st.dataframe(batch_df, use_container_width=True)
                    st.bar_chart(batch_df["Prediction"].value_counts())
                    st.download_button(
                        "Download Results CSV",
                        batch_df.to_csv(index=False),
                        file_name="tweetclaw_sentiment_results.csv",
                        mime="text/csv"
                    )
                else:
                    st.warning("No uploaded tweets survived preprocessing.")

    st.divider()

    st.subheader("Model Evaluation Results")

    if results_df is not None and selected_row is not None:
        metrics = {
            "Train accuracy": selected_row.get("train_accuracy"),
            "Train F1-macro": selected_row.get("train_f1_macro"),
            "Validation accuracy": selected_row.get("val_accuracy"),
            "Validation F1-macro": selected_row.get("val_f1_macro"),
        }

        metric_cols = st.columns(2)
        metric_items = [
            ("Train accuracy", metrics["Train accuracy"]),
            ("Train F1-macro", metrics["Train F1-macro"]),
            ("Validation accuracy", metrics["Validation accuracy"]),
            ("Validation F1-macro", metrics["Validation F1-macro"]),
        ]

        for index, (label, value) in enumerate(metric_items):
            if value is not None:
                metric_cols[index % 2].metric(label, f"{value:.4f}")

        with st.expander("Show best parameters"):
            st.write(selected_row.get("best_params", "N/A"))
    elif results_df is not None:
        st.info("Metrics are not available for the selected model. Showing available results below.")
        st.dataframe(results_df, use_container_width=True)
    else:
        st.info("Model evaluation results are not available yet. Run train_model.py to generate them.")


if __name__ == "__main__":
    main()
