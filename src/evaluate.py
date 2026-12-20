import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)

from src.config import (
    METRICS_PATH,
    PREDICTIONS_PATH,
    REPORT_DIR
)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    median_ae = median_absolute_error(
        y_test,
        predictions
    )

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2_Score": float(r2),
        "Median_Absolute_Error": float(median_ae)
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    results = pd.DataFrame({
        "Actual Price": y_test.values,
        "Predicted Price": predictions
    })

    results["Absolute Error"] = abs(
        results["Actual Price"]
        - results["Predicted Price"]
    )

    results.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print("\nMODEL EVALUATION")
    print("=" * 50)

    for name, value in metrics.items():
        print(f"{name}: {value:,.4f}")

    print("\nEvaluation reports saved.")

    return metrics