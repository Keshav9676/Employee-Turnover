"""
Employee Turnover Prediction App
Based on Employee_Turnover.ipynb.

Upload employee_turnover.csv (or place it beside this file).
The target column must be named Employee_Turnover.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET = "Employee_Turnover"

# Keep the same model settings and train/test split.
TEST_SIZE = 0.20
RANDOM_STATE = 42

st.set_page_config(
    page_title="Employee Turnover Predictor",
    page_icon="👥",
    layout="wide",
)

st.title("👥 Employee Turnover Prediction")
st.write(
    "Enter an employee's details and use the models from your notebook "
    "to predict whether the employee is likely to leave."
)


@st.cache_data
def read_csv_file(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


def load_data(uploaded_file):
    if uploaded_file is not None:
        return read_csv_file(uploaded_file.getvalue())

    local_csv = Path(__file__).with_name("employee_turnover.csv")
    if local_csv.exists():
        return pd.read_csv(local_csv)

    return None


def build_preprocessor(X):
    """Keep numeric features numeric; one-hot encode categorical features."""
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []

    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )
        transformers.append(("numeric", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers)


def create_models(preprocessor):
    return {
        "Logistic Regression (Baseline)": Pipeline(
            [
                ("preprocessing", preprocessor),
                ("classifier", LogisticRegression(max_iter=200)),
            ]
        ),
        "L1 Regularization (Lasso)": Pipeline(
            [
                ("preprocessing", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        l1_ratio=1,
                        solver="liblinear",
                        C=0.5,
                        max_iter=200
                        ),
                ),
            ]
        ),
        "L2 Regularization (Ridge)": Pipeline(
            [
                ("preprocessing", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        l1_ratio=0,
                        C=1,
                        max_iter=200
                        ),
                ),
            ]
        ),
    }


def make_input_form(X):
    """Render one interactive input for every feature in the training data."""
    values = {}

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    st.subheader("Enter employee information")
    st.caption(
        "The input fields are generated automatically from the columns "
        "in your uploaded training dataset."
    )

    left, right = st.columns(2)

    for index, column in enumerate(numeric_cols):
        series = pd.to_numeric(X[column], errors="coerce").dropna()
        default = float(series.median()) if not series.empty else 0.0
        minimum = float(series.min()) if not series.empty else default - 100.0
        maximum = float(series.max()) if not series.empty else default + 100.0

        with (left if index % 2 == 0 else right):
            values[column] = st.number_input(
                column.replace("_", " "),
                value=default,
                help=f"Training data range: {minimum:g} to {maximum:g}",
                key=f"input_{column}",
            )

    for index, column in enumerate(categorical_cols):
        observed = X[column].dropna()
        options = sorted(observed.astype(str).unique().tolist())

        if not options:
            options = ["Unknown"]

        with (left if index % 2 == 0 else right):
            values[column] = st.selectbox(
                column.replace("_", " "),
                options=options,
                key=f"input_{column}",
            )

    return pd.DataFrame([values], columns=X.columns)


# Sidebar: data source and target setup
with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader(
        "Upload employee_turnover.csv",
        type=["csv"],
        help=f"Your dataset must include a '{TARGET}' column.",
    )
    st.divider()
    st.caption("Models and settings")
    st.write("• Logistic Regression — max_iter=200")
    st.write("• L1 — liblinear, C=0.5")
    st.write("• L2 — C=1, max_iter=200")
    st.write("• Test split — 20%")
    st.write("• Random state — 42")

try:
    df = load_data(uploaded)
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

if df is None:
    st.info(
        "To start, upload your `employee_turnover.csv` file using the "
        "sidebar. You can alternatively put that CSV in the same folder "
        "as `app.py`."
    )
    st.stop()

if TARGET not in df.columns:
    st.error(
        f"Target column '{TARGET}' was not found. "
        f"Columns in your file: {', '.join(map(str, df.columns))}"
    )
    st.stop()

# Clean target and split features/target.
df = df.dropna(subset=[TARGET]).copy()
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Drop columns that are entirely empty.
empty_features = X.columns[X.isna().all()].tolist()
if empty_features:
    X = X.drop(columns=empty_features)

if X.empty:
    st.error("No usable feature columns were found in the dataset.")
    st.stop()

if y.nunique() < 2:
    st.error(f"'{TARGET}' must contain at least two different outcome classes.")
    st.stop()

# Summary
metric1, metric2, metric3 = st.columns(3)
metric1.metric("Employee records", f"{len(df):,}")
metric2.metric("Input features", len(X.columns))
metric3.metric("Outcome classes", y.nunique())

with st.expander("Preview training data"):
    st.dataframe(df.head(10), use_container_width=True)
    st.write("Target class counts")
    st.dataframe(y.value_counts().rename("Employees"), use_container_width=True)

# Split and train the notebook's three models.
class_counts = y.value_counts()
stratify = y if class_counts.min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    preprocessor = build_preprocessor(X_train)
    models = create_models(preprocessor)

    for model in models.values():
        model.fit(X_train, y_train)

except Exception as error:
    st.error(f"Model training failed: {error}")
    st.info(
        "Please check that your CSV has valid feature values and at least "
        "two outcome classes."
    )
    st.stop()

# Model evaluation
st.subheader("Model performance")
scores = []

for name, model in models.items():
    predictions = model.predict(X_test)
    scores.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
        }
    )

scores_df = pd.DataFrame(scores).set_index("Model")
st.dataframe(
    scores_df.style.format({"Accuracy": "{:.2%}"}),
    use_container_width=True,
)

st.caption(
    "Accuracy is measured on the held-out test set. "
    "It is not a guarantee that every individual prediction will be correct."
)

# Seaborn confusion matrix for the selected model.
st.subheader("Confusion matrix")
selected_eval_model = st.selectbox(
    "Choose a model to view its confusion matrix",
    list(models.keys()),
    key="confusion_matrix_model",
)
eval_predictions = models[selected_eval_model].predict(X_test)
labels = models[selected_eval_model].named_steps["classifier"].classes_
cm = confusion_matrix(y_test, eval_predictions, labels=labels)

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    linewidths=0.5,
    linecolor="white",
    ax=ax,
)
ax.set_xlabel("Predicted outcome")
ax.set_ylabel("Actual outcome")
ax.set_title(f"Confusion Matrix — {selected_eval_model}")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.divider()

# Interactive employee prediction
st.header("🔮 Predict for a new employee")
st.write(
    "Fill in the fields below. The available choices and numeric defaults "
    "come from your training dataset."
)

input_df = make_input_form(X)

model_choice = st.selectbox(
    "Choose prediction model",
    list(models.keys()),
    index=0,
)

if st.button("Predict employee turnover", type="primary", use_container_width=True):
    try:
        chosen_model = models[model_choice]
        prediction = chosen_model.predict(input_df)[0]

        st.subheader("Prediction result")
        st.metric("Predicted outcome", str(prediction))

        if hasattr(chosen_model, "predict_proba"):
            probabilities = chosen_model.predict_proba(input_df)[0]
            classes = chosen_model.named_steps["classifier"].classes_

            probability_df = pd.DataFrame(
                {
                    "Outcome": [str(label) for label in classes],
                    "Predicted probability": probabilities,
                }
            ).sort_values("Predicted probability", ascending=False)

            st.write("Model confidence (class probabilities)")
            st.dataframe(
                probability_df.style.format(
                    {"Predicted probability": "{:.2%}"}
                ),
                use_container_width=True,
            )
            st.bar_chart(
                probability_df.set_index("Outcome")["Predicted probability"]
            )

        st.caption(
            "This is a machine-learning estimate based on patterns in the "
            "training dataset, not a certainty about an employee's decision."
        )

    except Exception as error:
        st.error(f"Could not generate prediction: {error}")

with st.expander("See model evaluation details"):
    report_model = st.selectbox(
        "Evaluation report for",
        list(models.keys()),
        key="evaluation_model",
    )
    report_predictions = models[report_model].predict(X_test)
    report = classification_report(
        y_test,
        report_predictions,
        zero_division=0,
        output_dict=True,
    )
    st.dataframe(
        pd.DataFrame(report).transpose().round(3),
        use_container_width=True,
    )
