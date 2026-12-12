from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["question", "answer"]


def load_dataset(path: str) -> pd.DataFrame:
    """Read a CSV or JSON dataset into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError("Unsupported file type. Use .csv or .json")

    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Remember the original CSV line number (header is line 1) for source citations
    df["source_row"] = df.index + 2
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove empty and duplicate records. Returns the cleaned data and a report."""
    report = {"rows_before": len(df)}
    df = df.copy()

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    report["dropped_missing"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=REQUIRED_COLUMNS, keep="first")
    report["dropped_duplicates"] = before - len(df)

    df = df.reset_index(drop=True)
    report["rows_after"] = len(df)
    return df, report


if __name__ == "__main__":
    raw = load_dataset("data/college_faq.csv")
    cleaned, report = clean_dataset(raw)
    print(report)
    print(cleaned.head())