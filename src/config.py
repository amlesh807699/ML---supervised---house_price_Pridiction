from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "king_county_house_data.csv"
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = MODEL_DIR / "house_price_model.joblib"

METRICS_PATH = REPORT_DIR / "metrics.json"

PREDICTIONS_PATH = REPORT_DIR / "test_predictions.csv"

RANDOM_STATE = 42

TEST_SIZE = 0.20

TARGET_COLUMN = "price"

REQUIRED_COLUMNS = [
    "date",
    "price",
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "street",
    "city",
    "statezip",
    "country",
]

NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "renovation_year",
    "was_renovated",
    "sale_year",
    "sale_month",
]

CATEGORICAL_FEATURES = [
    "city",
    "statezip",
]