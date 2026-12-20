# House Price Prediction | Machine Learning

A Machine Learning regression project that predicts residential house prices using property characteristics and historical housing data.

The project follows a modular ML pipeline covering data loading, data cleaning, feature engineering, preprocessing, model training, hyperparameter tuning, evaluation, and model serialization.

## Project Overview

The objective of this project is to develop a regression model capable of predicting house prices based on property-related features such as:

- Number of bedrooms and bathrooms.
- Living area and lot size.
- Number of floors.
- Waterfront and property view.
- Property condition.
- Construction and renovation year.
- City and ZIP code.
- Sale date.

The project currently uses an Extra Trees Regressor with a Scikit-learn preprocessing pipeline and hyperparameter optimization through RandomizedSearchCV.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Scikit-learn | ML algorithms and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| XGBoost | Additional ML algorithm exploration |
| Joblib | Model serialization |

## Project Structure

```text
house-price-prediction/
│
├── data/
│   ├── raw/
│   │   └── house_data.csv
│   └── processed/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── house_price_model.joblib
│
├── reports/
│   ├── figures/
│   ├── metrics.json
│   └── test_predictions.csv
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Workflow

### 1. Data Loading

- Load the housing dataset using Pandas.
- Validate the dataset and required columns.
- Check dataset availability and file format.

### 2. Data Cleaning

- Remove missing or invalid target prices.
- Remove duplicate records.
- Convert target values into numeric format.
- Validate the remaining dataset before training.

### 3. Feature Engineering

Extract meaningful features from existing columns:

- Extract sale year and sale month from the date.
- Extract renovation year.
- Create a `was_renovated` indicator.
- Remove unnecessary columns such as street and country.

### 4. Data Preprocessing

**Numerical features:**
- Missing value imputation using median.
- Standardization using StandardScaler.

**Categorical features:**
- Missing value imputation using most frequent values.
- One-hot encoding using OneHotEncoder.
- Handle unseen categories using `handle_unknown="ignore"`.

The preprocessing operations are integrated into a Scikit-learn Pipeline to ensure consistent transformations during training and prediction.

### 5. Model Training

**Algorithm:** Extra Trees Regressor

The dataset is divided into:

- 80% training data.
- 20% testing data.

A `TransformedTargetRegressor` applies `log1p` to the target price during training and `expm1` to convert predictions back to the original price scale.

### 6. Hyperparameter Optimization

RandomizedSearchCV is used to find suitable model hyperparameters.

Parameters optimized:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_features`

Configuration:

- 20 random parameter combinations.
- 5-fold cross-validation.
- RMSE-based scoring.
- Fixed random state for reproducibility.

### 7. Model Evaluation

The trained model is evaluated using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² Score | Explained variance |
| Median AE | Median Absolute Error |

Evaluation results are saved in `reports/metrics.json`, and test predictions are saved in `reports/test_predictions.csv`.

## Model Performance

Initial evaluation results:

| Metric | Result |
|---|---:|
| MAE | $103,647.71 |
| RMSE | $224,225.24 |
| R² Score | 0.6620 |
| Median Absolute Error | $50,183.71 |

**Interpretation:**

- R² of 0.662 indicates that the model explains approximately 66.2% of the variance in the test-set house prices.
- MAE indicates an average absolute prediction error of approximately $103,648.
- RMSE penalizes larger prediction errors more heavily than MAE.
- Median Absolute Error indicates that half of the absolute prediction errors are at or below approximately $50,184.

These are baseline evaluation results and can improve through further experimentation and model optimization.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd house-price-prediction
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Configuration

Place your CSV dataset inside:

```text
data/raw/
```

Update the dataset path in `src/config.py` if your filename is different.

The current dataset used in this project contains King County / Seattle-area housing sales records from Washington, USA.

## Run the Project

Start the training process:

```bash
python main.py
```

The pipeline will:

1. Load the dataset.
2. Clean invalid records.
3. Split features and target.
4. Build the preprocessing and regression pipeline.
5. Perform hyperparameter tuning.
6. Train the best model.
7. Evaluate the model on test data.
8. Save evaluation reports.
9. Serialize the trained model using Joblib.

## Model Artifacts

After successful training, the following files are generated:

```text
models/
└── house_price_model.joblib

reports/
├── metrics.json
└── test_predictions.csv
```

The saved model contains the complete fitted pipeline, including feature engineering, preprocessing, and regression model.

## Future Improvements

- Perform detailed residual and error analysis.
- Visualize actual vs predicted prices.
- Analyze feature importance.
- Investigate outliers and extreme prices.
- Compare Extra Trees, Random Forest, Gradient Boosting, and XGBoost.
- Improve model performance through feature selection and additional tuning.
- Add robust validation and model comparison reports.

## Key Learning Outcomes

Through this project, the following Machine Learning concepts are implemented:

- Regression modeling.
- Data cleaning and validation.
- Feature engineering.
- Numerical and categorical preprocessing.
- Scikit-learn Pipelines.
- Target transformation.
- Cross-validation.
- Hyperparameter optimization.
- Regression evaluation metrics.
- Model serialization using Joblib.

## Disclaimer

This project is developed for Machine Learning practice and educational purposes. Predictions are based on historical housing data and should not be treated as professional property valuations.

---

**Project:** House Price Prediction

**Domain:** Machine Learning | Supervised Learning | Regression

**Primary Model:** Extra Trees Regressor

**Language:** Python
