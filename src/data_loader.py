from pathlib import Path
import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load housing dataset from CSV.

    Args:
        file_path: Path to CSV file.

    Returns:
        Loaded pandas DataFrame.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    df.columns = df.columns.str.strip()

    print("\nDataset loaded successfully!")
    print(f"File: {path.resolve()}")

    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Perform basic dataset validation.
    """

    if df is None or df.empty:
        raise ValueError("Invalid or empty DataFrame.")

    required_columns = ["price"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    print("\nDataset validation successful!")