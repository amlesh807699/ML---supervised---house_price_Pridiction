import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class HouseFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        df = X.copy()

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        # -------------------------------
        # Date feature engineering
        # -------------------------------

        if "date" in df.columns:

            date = pd.to_datetime(
                df["date"],
                errors="coerce"
            )

            df["sale_year"] = date.dt.year

            df["sale_month"] = date.dt.month

            df = df.drop(columns=["date"])

        # -------------------------------
        # Renovation feature engineering
        # -------------------------------

        if "yr_renovated" in df.columns:

            renovation = pd.to_numeric(
                df["yr_renovated"],
                errors="coerce"
            )

            df["was_renovated"] = (
                renovation.fillna(0) > 0
            ).astype(int)

            df["renovation_year"] = renovation.where(
                renovation > 0
            )

            df = df.drop(
                columns=["yr_renovated"]
            )

        # -------------------------------
        # Remove unhelpful identifiers
        # -------------------------------

        columns_to_drop = [
            "street",
            "country",
        ]

        df = df.drop(
            columns=columns_to_drop,
            errors="ignore"
        )

        return df