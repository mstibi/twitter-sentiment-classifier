import os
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
            cleaned_text = clean_text(text)

            if cleaned_text.strip() == "":
                st.error(
                    "After preprocessing, no meaningful words remain in your input. "
                    "Try writing a longer or different sentence."
                )
                return

            prediction = model.predict([cleaned_text])[0]
            confidence = None

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([cleaned_text])[0]
                classes = list(model.classes_)
                if prediction in classes:
                    confidence = proba[classes.index(prediction)]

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
                st.write(cleaned_text if cleaned_text else "_[empty after preprocessing]_")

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