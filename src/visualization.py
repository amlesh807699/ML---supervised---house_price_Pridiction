from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")


def save_figure(
    filename: str,
    output_directory: str
) -> None:
    """Save current Matplotlib figure."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()

    plt.savefig(
        output_path / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def missing_values_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    plt.figure(figsize=(12, 6))

    sns.heatmap(
        df.isnull(),
        cbar=False,
        yticklabels=False,
        cmap="viridis"
    )

    plt.title("Missing Values Visualization")

    save_figure(
        "missing_values.png",
        output_directory
    )


def area_type_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    if "area_type" not in df.columns:
        return

    plt.figure(figsize=(10, 5))

    order = df["area_type"].value_counts().index

    sns.countplot(
        data=df,
        x="area_type",
        order=order
    )

    plt.title("Area Type Distribution")
    plt.xlabel("Area Type")
    plt.ylabel("Number of Properties")

    plt.xticks(rotation=30)

    save_figure(
        "area_type_distribution.png",
        output_directory
    )


def location_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    if "location" not in df.columns:
        return

    plt.figure(figsize=(12, 6))

    top_locations = (
        df["location"]
        .fillna("Unknown")
        .value_counts()
        .head(15)
    )

    sns.barplot(
        x=top_locations.values,
        y=top_locations.index
    )

    plt.title("Top 15 House Locations")
    plt.xlabel("Number of Properties")
    plt.ylabel("Location")

    save_figure(
        "top_locations.png",
        output_directory
    )


def property_size_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    if "size" not in df.columns:
        return

    plt.figure(figsize=(12, 6))

    top_sizes = (
        df["size"]
        .fillna("Unknown")
        .value_counts()
        .head(15)
    )

    sns.barplot(
        x=top_sizes.index,
        y=top_sizes.values
    )

    plt.title("Property Size Distribution")
    plt.xlabel("Property Size")
    plt.ylabel("Number of Properties")

    plt.xticks(rotation=45)

    save_figure(
        "property_size_distribution.png",
        output_directory
    )


def price_distribution_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    if "price" not in df.columns:
        return

    price = pd.to_numeric(
        df["price"],
        errors="coerce"
    ).dropna()

    plt.figure(figsize=(10, 5))

    sns.histplot(
        price,
        bins=50,
        kde=True
    )

    plt.title("House Price Distribution")
    plt.xlabel("Price (Lakhs)")
    plt.ylabel("Frequency")

    save_figure(
        "price_distribution.png",
        output_directory
    )


def price_boxplot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    price = pd.to_numeric(
        df["price"],
        errors="coerce"
    ).dropna()

    plt.figure(figsize=(10, 4))

    sns.boxplot(x=price)

    plt.title("House Price Outlier Analysis")
    plt.xlabel("Price (Lakhs)")

    save_figure(
        "price_boxplot.png",
        output_directory
    )


def feature_price_plot(
    df: pd.DataFrame,
    feature: str,
    output_directory: str
) -> None:

    if feature not in df.columns:
        return

    temp = df[[feature, "price"]].copy()

    temp[feature] = pd.to_numeric(
        temp[feature],
        errors="coerce"
    )

    temp["price"] = pd.to_numeric(
        temp["price"],
        errors="coerce"
    )

    temp = temp.dropna()

    if temp.empty:
        return

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=temp,
        x=feature,
        y="price"
    )

    plt.title(f"{feature} vs House Price")

    save_figure(
        f"{feature}_vs_price.png",
        output_directory
    )


def parse_total_sqft(value):
    """
    Exploratory conversion of total_sqft.

    Numeric values remain unchanged.
    Ranges are represented by their midpoint.
    Other unit formats are left as missing for now.
    """

    if pd.isna(value):
        return float("nan")

    value = str(value).replace(",", "").strip()

    range_match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)",
        value
    )

    if range_match:
        lower = float(range_match.group(1))
        upper = float(range_match.group(2))

        return (lower + upper) / 2

    try:
        return float(value)
    except ValueError:
        return float("nan")


def area_price_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    if "total_sqft" not in df.columns:
        return

    temp = df[["total_sqft", "price"]].copy()

    temp["total_sqft_numeric"] = (
        temp["total_sqft"].apply(parse_total_sqft)
    )

    temp["price"] = pd.to_numeric(
        temp["price"],
        errors="coerce"
    )

    temp = temp.dropna(
        subset=["total_sqft_numeric", "price"]
    )

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=temp,
        x="total_sqft_numeric",
        y="price",
        alpha=0.5
    )

    plt.title("Total Square Feet vs House Price")
    plt.xlabel("Total Square Feet")
    plt.ylabel("Price (Lakhs)")

    save_figure(
        "area_vs_price.png",
        output_directory
    )


def correlation_plot(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    numeric_df = df.select_dtypes(
        include=["number"]
    )

    if numeric_df.shape[1] < 2:
        print("Not enough numerical columns for correlation.")
        return

    correlation = numeric_df.corr()

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Feature Correlation Heatmap")

    save_figure(
        "correlation_heatmap.png",
        output_directory
    )


def generate_all_visualizations(
    df: pd.DataFrame,
    output_directory: str
) -> None:

    print("\nGenerating visualizations...")

    missing_values_plot(df, output_directory)

    area_type_plot(df, output_directory)

    location_plot(df, output_directory)

    property_size_plot(df, output_directory)

    price_distribution_plot(df, output_directory)

    price_boxplot(df, output_directory)

    feature_price_plot(
        df,
        "bath",
        output_directory
    )

    feature_price_plot(
        df,
        "balcony",
        output_directory
    )

    area_price_plot(df, output_directory)

    correlation_plot(df, output_directory)

    print("All visualizations generated!")