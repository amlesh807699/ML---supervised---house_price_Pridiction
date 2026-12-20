import joblib

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    KFold
)

from src.config import (
    DATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TARGET_COLUMN
)

from src.data_loader import load_dataset

from src.preprocessing import build_model_pipeline

from src.evaluate import evaluate_model


def clean_dataset(df: pd.DataFrame):

    print("\nDATA CLEANING")
    print("=" * 50)

    original_rows = len(df)

    # Remove invalid target values
    df = df[
        df[TARGET_COLUMN].notna()
        & (df[TARGET_COLUMN] > 0)
    ].copy()

    # Remove exact duplicates
    df = df.drop_duplicates().copy()

    # Ensure target is numeric
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET_COLUMN]
    )

    print("Original rows:", original_rows)
    print("Clean rows:", len(df))
    print("Removed rows:", original_rows - len(df))

    if len(df) < 50:
        raise ValueError(
            "Not enough valid records for model training."
        )

    return df


def train_model():

    # -------------------------------
    # Load data
    # -------------------------------

    df = load_dataset(str(DATA_PATH))
    # -------------------------------
    # Clean data
    # -------------------------------

    df = clean_dataset(df)

    # -------------------------------
    # Split features and target
    # -------------------------------

    X = df.drop(
        columns=[TARGET_COLUMN]
    )

    y = df[TARGET_COLUMN]

    # -------------------------------
    # Train-test split
    # -------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print("\nTRAINING DATA:", X_train.shape)
    print("TEST DATA:", X_test.shape)

    # -------------------------------
    # Build pipeline
    # -------------------------------

    pipeline = build_model_pipeline()

    # -------------------------------
    # Hyperparameter search
    # -------------------------------

    parameter_distributions = {

        "regressor__model__n_estimators": [
            200,
            300,
            500,
            700
        ],

        "regressor__model__max_depth": [
            None,
            15,
            20,
            30,
            40
        ],

        "regressor__model__min_samples_split": [
            2,
            5,
            10
        ],

        "regressor__model__min_samples_leaf": [
            1,
            2,
            4
        ],

        "regressor__model__max_features": [
            0.7,
            1.0,
            "sqrt"
        ]
    }

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=pipeline,

        param_distributions=parameter_distributions,

        n_iter=20,

        scoring="neg_root_mean_squared_error",

        cv=cv,

        verbose=2,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        refit=True,

        error_score="raise"
    )

    # -------------------------------
    # Model training and tuning
    # -------------------------------

    print("\nStarting hyperparameter tuning...")

    search.fit(
        X_train,
        y_train
    )

    best_model = search.best_estimator_

    print("\nBEST PARAMETERS:")
    print(search.best_params_)

    print(
        "\nBest cross-validation RMSE:",
        -search.best_score_
    )

    # -------------------------------
    # Model evaluation
    # -------------------------------

    metrics = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    # -------------------------------
    # Save trained model
    # -------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print("\nMODEL SAVED SUCCESSFULLY")
    print(MODEL_PATH)

    return best_model, metrics