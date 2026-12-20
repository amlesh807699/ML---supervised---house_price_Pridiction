import joblib
import pandas as pd

from src.config import MODEL_PATH


def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run training first."
        )

    # Load only trusted model files.
    return joblib.load(MODEL_PATH)


def predict_house(house_data: dict) -> float:

    model = load_trained_model()

    input_df = pd.DataFrame([house_data])

    prediction = model.predict(input_df)

    return float(prediction[0])


if __name__ == "__main__":

    sample_house = {

        "date": "2014-07-10",

        "bedrooms": 3,

        "bathrooms": 2.5,

        "sqft_living": 2000,

        "sqft_lot": 8000,

        "floors": 1,

        "waterfront": 0,

        "view": 0,

        "condition": 3,

        "sqft_above": 1500,

        "sqft_basement": 500,

        "yr_built": 1990,

        "yr_renovated": 0,

        "street": "Example Street",

        "city": "Seattle",

        "statezip": "WA 98103",

        "country": "USA"
    }

    price = predict_house(sample_house)

    print("\nHOUSE PRICE PREDICTION")
    print("=" * 40)

    print(f"Predicted Price: ${price:,.2f}")