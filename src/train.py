import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


DATA_PATH = "data/ai4i2020.csv"
MODEL_PATH = "models/best_model.pkl"


# -------------------------------------------------
# 1. Load dataset
# -------------------------------------------------
def load_data():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset loaded successfully: {df.shape}")
    print("\nColumns:")
    print(df.columns.tolist())

    return df


# -------------------------------------------------
# 2. Prepare dataset
# -------------------------------------------------
def prepare_data(df):

    # Remove identifiers and failure-type columns.
    # Failure-type columns are removed to prevent target leakage.
    columns_to_drop = [
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]

    existing_columns = [
        column
        for column in columns_to_drop
        if column in df.columns
    ]

    df = df.drop(columns=existing_columns)

    X = df.drop(columns=["Machine failure"])
    y = df["Machine failure"]

    print("\nTarget distribution:")
    print(y.value_counts())

    return X, y


# -------------------------------------------------
# 3. Build preprocessing pipeline
# -------------------------------------------------
def build_preprocessor(X):

    categorical_features = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    print("\nNumerical features:")
    print(numerical_features)

    print("\nCategorical features:")
    print(categorical_features)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            )
        ]
    )

    return preprocessor


# -------------------------------------------------
# 4. Train and evaluate models
# -------------------------------------------------
def train_models(
    X_train,
    X_test,
    y_train,
    y_test
):

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42
            ),

        "XGBoost":
            XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                eval_metric="logloss"
            )
    }

    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training {name}")
        print("=" * 60)

        preprocessor = build_preprocessor(X_train)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model)
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        print(f"\nAccuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        if f1 > best_f1:

            best_f1 = f1
            best_model = pipeline
            best_model_name = name

    return (
        best_model,
        best_model_name,
        best_f1
    )


# -------------------------------------------------
# Main ML pipeline
# -------------------------------------------------
def main():

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples :", len(X_test))

    best_model, best_name, best_f1 = (
        train_models(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    print(f"Best Model : {best_name}")
    print(f"Best F1    : {best_f1:.4f}")
    print(f"Saved To   : {MODEL_PATH}")


if __name__ == "__main__":
    main()