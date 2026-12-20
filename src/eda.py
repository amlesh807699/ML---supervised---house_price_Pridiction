import pandas as pd
from pathlib import Path


def dataset_overview(df: pd.DataFrame) -> None:
    """Display basic dataset information."""

    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print("\nDataset Shape:", df.shape)

    print("\nTotal Rows:", df.shape[0])
    print("Total Columns:", df.shape[1])

    print("\nColumn Names:")
    for column in df.columns:
        print("-", column)

    print("\nFirst 5 Records:")
    print(df.head().to_string())

    print("\nLast 5 Records:")
    print(df.tail().to_string())

    print("\nRandom 5 Records:")
    print(df.sample(
        n=min(5, len(df)),
        random_state=42
    ).to_string())


def data_type_analysis(df: pd.DataFrame) -> None:
    """Analyze data types and non-null values."""

    print("\n" + "=" * 60)
    print("DATA TYPE ANALYSIS")
    print("=" * 60)

    print("\nDataFrame Information:")
    df.info()

    type_report = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Non-Null Count": df.notnull().sum(),
        "Null Count": df.isnull().sum()
    })

    print("\nData Type Report:")
    print(type_report)


def statistical_analysis(df: pd.DataFrame) -> None:
    """Generate numerical and categorical statistics."""

    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)

    print("\nNumerical Statistics:")
    print(df.describe().T)

    print("\nCategorical Statistics:")
    print(df.describe(include="object").T)


def missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze missing values."""

    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing_count = df.isnull().sum()

    missing_percentage = (
        missing_count / len(df)
    ) * 100

    report = pd.DataFrame({
        "Missing Count": missing_count,
        "Missing Percentage": missing_percentage
    })

    report = report.sort_values(
        by="Missing Percentage",
        ascending=False
    )

    print(report.to_string())

    return report


def duplicate_analysis(df: pd.DataFrame) -> None:
    """Analyze duplicate records."""

    print("\n" + "=" * 60)
    print("DUPLICATE ANALYSIS")
    print("=" * 60)

    duplicate_count = df.duplicated().sum()

    duplicate_percentage = (
        duplicate_count / len(df)
    ) * 100

    print("Duplicate Records:", duplicate_count)

    print(
        f"Duplicate Percentage: "
        f"{duplicate_percentage:.2f}%"
    )


def categorical_analysis(df: pd.DataFrame) -> None:
    """Analyze categorical columns."""

    print("\n" + "=" * 60)
    print("CATEGORICAL FEATURE ANALYSIS")
    print("=" * 60)

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        print(f"\nFeature: {column}")

        print(
            df[column]
            .value_counts(dropna=False)
            .head(15)
            .to_string()
        )


def target_analysis(
    df: pd.DataFrame,
    target: str = "price"
) -> None:
    """Analyze target variable."""

    print("\n" + "=" * 60)
    print("TARGET VARIABLE ANALYSIS")
    print("=" * 60)

    if target not in df.columns:
        print(f"Target column '{target}' not found.")
        return

    price = pd.to_numeric(
        df[target],
        errors="coerce"
    )

    print("\nTarget Statistics:")

    print("Mean:", price.mean())
    print("Median:", price.median())
    print("Minimum:", price.min())
    print("Maximum:", price.max())
    print("Standard Deviation:", price.std())

    print("\nTarget Skewness:", price.skew())


def save_eda_reports(
    df: pd.DataFrame,
    output_directory: str
) -> None:
    """Save statistical reports as CSV files."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    missing_report = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().sum() / len(df)
        ) * 100
    })

    missing_report.to_csv(
        output_path / "missing_values.csv"
    )

    df.describe(include="all").T.to_csv(
        output_path / "dataset_statistics.csv"
    )

    print("\nEDA reports saved successfully!")