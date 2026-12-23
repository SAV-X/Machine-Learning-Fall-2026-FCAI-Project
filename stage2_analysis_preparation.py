
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from stage1_preprocessing import run_stage1



def validate_array(data, column_names):
    if not isinstance(data, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if data.ndim != 2:
        raise ValueError("Input must be a 2D array.")

    if len(column_names) != data.shape[1]:
        raise ValueError("Column names do not match the array shape.")

    df = pd.DataFrame(data, columns=column_names)

    print("Data Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isna().sum())

    print("\nTotal Missing Values:")
    print(df.isna().sum().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    return data.copy()


def plot_correlation_heatmap(data, column_names, selected_columns=None):
    df = pd.DataFrame(data, columns=column_names)

    if selected_columns is not None:
        df = df[selected_columns]

    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(14, 11))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        square=True,
        linewidths=0.5
    )

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    return correlation.to_numpy()


def outlier_report_iqr(data, column_names, selected_columns=None):
    df = pd.DataFrame(data, columns=column_names)

    if selected_columns is not None:
        df = df[selected_columns]

    numeric_df = df[
    [
        column for column in df.select_dtypes(include="number").columns
        if column not in ("Classes", "Month_sin", "Month_cos")
        and not column.startswith("Region_")
    ]
]
    report = []

    for column in numeric_df.columns:
        values = numeric_df[column].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = values[
            (values < lower_bound) | (values > upper_bound)
        ]

        report.append({
            "Column": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outliers Count": len(outliers)
        })

    return pd.DataFrame(report)


def scale_data(data):
    scaled_data = data.copy()


    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(data)

    return scaled_data


