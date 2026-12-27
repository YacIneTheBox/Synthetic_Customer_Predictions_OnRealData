"""
CHECK AND CLEAN THE DATA

Checks:
  1. Missing values
  2. Duplicate rows
  3. Impossible values (0/1 columns, recency 1-12, no negative $)
  4. Logic between answers (a buyer must have visited and spent > 0)
Fix:
  5. Typo in the original file: "Surburban" -> "Suburban"

Note on duplicates: the file has no customer ID and only a few columns, so two
DIFFERENT customers can have exactly the same row (same recency, same $29.99
purchase, no visit...). These are not errors, so we keep them.
"""
from src.student_a.load_data import load_data


def clean_data(df):
    rows_before = len(df)
    columns = [c for c in df.columns if c != "customer_id"]   # ID is new, ignore it

    # 1. Missing values
    print("1. Missing values per column:")
    print(df[columns].isna().sum().to_string())

    # 2. Duplicate rows
    duplicates = df[columns].duplicated()
    print("\n2. Duplicate rows:", duplicates.sum())
    print("   Of which with history = $29.99:", (duplicates & (df["history"] == 29.99)).sum())
    print("   -> different customers with the same small purchase: KEPT, not errors")

    # 3. Impossible values
    print("\n3. Impossible values:")
    for col in ["mens", "womens", "newbie", "visit", "conversion"]:
        wrong = (~df[col].isin([0, 1])).sum()
        print(f"   {col} not 0 or 1:", wrong)
    print("   recency outside 1-12:", (~df["recency"].between(1, 12)).sum())
    print("   negative history:", (df["history"] < 0).sum())
    print("   negative spend:", (df["spend"] < 0).sum())
    print("   bought neither men's nor women's:", ((df["mens"] == 0) & (df["womens"] == 0)).sum())

    # 4. Logic between the answers
    print("\n4. Logic between the answers:")
    print("   bought but did not visit:", ((df["conversion"] == 1) & (df["visit"] == 0)).sum())
    print("   bought but spent $0:", ((df["conversion"] == 1) & (df["spend"] == 0)).sum())
    print("   spent > $0 but did not buy:", ((df["spend"] > 0) & (df["conversion"] == 0)).sum())

    # 5. Fix the typo
    typos = (df["zip_code"] == "Surburban").sum()
    df["zip_code"] = df["zip_code"].replace("Surburban", "Suburban")
    print(f"\n5. Typo fixed: 'Surburban' -> 'Suburban' ({typos} rows)")

    print(f"\nRows before: {rows_before} | Rows after: {len(df)}")
    return df


if __name__ == "__main__":
    clean_data(load_data())
