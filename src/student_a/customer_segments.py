"""
CUSTOMER SEGMENTS - make groups of similar customers

Marketing logic (RFM):
  bought         -> WHAT they bought last year (men's, women's, both)
  last_purchase  -> WHEN they last bought   (R = Recency)
  spent          -> HOW MUCH they spent      (M = Monetary)
"""
import pandas as pd
from src.student_a.load_data import load_data


def what_bought(row):
    if row["mens"] == 1 and row["womens"] == 1:
        return "Both"
    elif row["mens"] == 1:
        return "Men's only"
    else:
        return "Women's only"


def add_segments(df):
    df["bought"] = df.apply(what_bought, axis=1)

    df["last_purchase"] = pd.cut(df["recency"], bins=[0, 3, 6, 9, 12],
                                 labels=["1-3 months", "4-6 months", "7-9 months", "10-12 months"])

    df["spent"] = pd.cut(df["history"], bins=[0, 100, 350, 99999],
                         labels=["Low (<$100)", "Medium ($100-350)", "High (>$350)"])
    return df


if __name__ == "__main__":
    df = add_segments(load_data())
    print(df[["bought", "last_purchase", "spent"]].head())
    print("\nCustomers per 'bought' group:")
    print(df["bought"].value_counts())
