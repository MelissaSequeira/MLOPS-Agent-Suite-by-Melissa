
import pandas as pd


def inspect_dataset(file_path):

    # Read CSV
    df = pd.read_csv(file_path)

    # Dataset dimensions
    rows, columns = df.shape

    # Identify numerical columns
    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # Identify categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Missing values
    missing_values = df.isnull().sum().to_dict()

    # Return dataset information
    summary = {
        "rows": int(rows),
        "columns": int(columns),
        "column_names": df.columns.tolist(),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values": {
            key: int(value)
            for key, value in missing_values.items()
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "preview": df.head(5).fillna("").to_dict(
            orient="records"
        )
    }

    return summary
