"""
STEP 2 - The A/B test result for all customers

For each e-mail group: % who visited, % who bought, average $ spent.
"""
from src.student_a.load_data import load_data


def ab_test_results(df):
    return df.groupby("email")[["visit", "conversion", "spend"]].mean().round(4)


if __name__ == "__main__":
    df = load_data()
    print(ab_test_results(df))
