import numpy as np
import pandas as pd






def clean_date(value):
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()

    if text.isdigit():
        return pd.to_datetime(
            float(text),
            unit="D",
            origin="1899-12-30",
            errors="coerce"
        )

    if "/" in text:
        return pd.to_datetime(
            text,
            format="%m/%d/%Y",
            errors="coerce"
        )

    if "-" in text:
        return pd.to_datetime(
            text + "-2021",
            format="%d-%b-%Y",
            errors="coerce"
        )

    return pd.NaT





def preprocess_dataframe(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.astype(str).str.strip()

    if "Classes" not in df.columns:
        raise KeyError("Required column 'Classes' was not found.")

    df["Classes"] = df["Classes"].astype("string").str.strip().str.lower()

    region_column = next(
        (column for column in ("Bejaia 2021", "Region_raw", "Region")
         if column in df.columns),
        None
    )
    if region_column is None:
        raise KeyError(
            "Expected a region column: 'Bejaia 2021', 'Region_raw', or 'Region'."
        )

    df["Region"] = (
        df[region_column]
        .astype("string")
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.replace(r"\s*\d{4}$", "", regex=True)
        .str.strip()
    )

    if df["Region"].isna().any() or df["Region"].eq("").any():
        raise ValueError("The region column contains missing or empty values.")

    if "DATE" in df.columns:
        dates = df["DATE"].apply(clean_date)
    elif {"day", "month", "year"}.issubset(df.columns):
        dates = pd.to_datetime(
            {
                "year": pd.to_numeric(df["year"], errors="coerce"),
                "month": pd.to_numeric(df["month"], errors="coerce"),
                "day": pd.to_numeric(df["day"], errors="coerce")
            },
            errors="coerce"
        )
    else:
        raise KeyError(
            "Date information was not found. Expected 'DATE' or "
            "the columns 'day', 'month', and 'year'."
        )

    if dates.isna().any():
        invalid_rows = dates[dates.isna()].index.tolist()
        raise ValueError(f"Invalid or missing dates in rows: {invalid_rows[:10]}")

    month = dates.dt.month
    df["Month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["Month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)

    class_mapping = {"fire": 1, "not fire": -1}
    unknown_classes = sorted(set(df["Classes"].dropna()) - set(class_mapping))
    if df["Classes"].isna().any() or unknown_classes:
        raise ValueError(
            f"Unexpected values in 'Classes': {unknown_classes or 'missing values'}"
        )

    df["Classes"] = df["Classes"].map(class_mapping)

    region_encoded = pd.get_dummies(
        df["Region"],
        prefix="Region",
        dtype=int
    )

    columns_to_drop = [
        column for column in (
            "DATE", "DATE_clean", "day", "month", "year", "Month",
            "Region", "Region_raw", "Bejaia 2021"
        )
        if column in df.columns
    ]
    df = df.drop(columns=columns_to_drop)
    df = pd.concat([df, region_encoded], axis=1)

    numeric_df = df.select_dtypes(include=[np.number]).copy()

    if numeric_df.isna().any().any():
        missing = numeric_df.columns[numeric_df.isna().any()].tolist()
        raise ValueError(f"Missing numeric values in columns: {missing}")

    non_numeric = df.columns.difference(numeric_df.columns).tolist()
    if non_numeric:
        raise TypeError(f"Non-numeric columns remain: {non_numeric}")

    target_cols = [col for col in ("FWI", "Classes") if col in numeric_df.columns]
    other_cols = [col for col in numeric_df.columns if col not in target_cols]
    numeric_df = numeric_df[other_cols + target_cols]
    return numeric_df


def run_stage1(file_path, return_columns=False):
    processed_df = preprocess_dataframe(file_path)
    data_array = processed_df.to_numpy(dtype=np.float64)
    column_names = processed_df.columns.tolist()

    # print("Stage 1 completed.")
    # print("Output type:", type(data_array))
    # print("Array shape:", data_array.shape)
    # print("Columns order:", column_names)

    if return_columns:
        return data_array, column_names

    return data_array


if __name__ == "__main__":
    data_array, column_names = run_stage1(
    "dataset.csv",
    return_columns=True
)
    print(data_array[:5,:])
    print(type(data_array))
