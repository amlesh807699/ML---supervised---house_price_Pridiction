from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.ensemble import ExtraTreesRegressor

from sklearn.compose import TransformedTargetRegressor

from src.features import HouseFeatureEngineer

from src.config import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def build_model_pipeline():

    # -------------------------------
    # Numerical preprocessing
    # -------------------------------

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),

            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # -------------------------------
    # Categorical preprocessing
    # -------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5
                )
            )
        ]
    )

    # -------------------------------
    # Column transformer
    # -------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),

            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],

        remainder="drop"
    )

    # -------------------------------
    # ML model
    # -------------------------------

    model = ExtraTreesRegressor(
        random_state=42,
        n_jobs=-1
    )

    # -------------------------------
    # Complete pipeline
    # -------------------------------

    pipeline = Pipeline(
        steps=[
            (
                "features",
                HouseFeatureEngineer()
            ),

            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                model
            )
        ]
    )

    # -------------------------------
    # Target transformation
    # -------------------------------

    final_pipeline = TransformedTargetRegressor(
        regressor=pipeline,
        func=lambda y: __import__("numpy").log1p(y),
        inverse_func=lambda y: __import__("numpy").expm1(y),
        check_inverse=False
    )

    return final_pipeline