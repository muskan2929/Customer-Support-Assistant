"""Loads the FAQ dataset from a CSV file into a pandas DataFrame."""

import pandas as pd


def load_faq_data(csv_path: str = "data/faq.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required_columns = {"question", "answer", "category"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_columns}")

    df = df.dropna(subset=["question", "answer"])
    return df


if __name__ == "__main__":
    faq_df = load_faq_data()
    print(f"✅ Loaded {len(faq_df)} FAQ entries")
    print(faq_df.head())
