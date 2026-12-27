"""
GROUND TRUTH - the real effect of each e-mail (uplift) = the TRUTH TABLE

Uplift = average WITH the e-mail - average with NO e-mail
Example: men's e-mail -> $1.42 spent, no e-mail -> $0.65 spent  =>  uplift = +$0.77

Bootstrap: we re-draw the customers many times at random and recompute
the uplift. If 95% of the results are above 0, the effect is REAL, not luck.
"""
import numpy as np
import pandas as pd
from src.student_a.load_data import load_data
from src.student_a.customer_segments import add_segments


def uplift(group, email_name, answer="spend"):
    with_email = group[group["email"] == email_name][answer].mean()
    no_email = group[group["email"] == "No E-Mail"][answer].mean()
    return with_email - no_email


def uplift_interval(group, email_name, answer="spend", n_draws=500):
    results = []
    for i in range(n_draws):
        redraw = group.sample(frac=1, replace=True, random_state=i)   # random re-draw
        results.append(uplift(redraw, email_name, answer))
    low = np.percentile(results, 2.5)
    high = np.percentile(results, 97.5)
    return round(float(low), 2), round(float(high), 2)


def truth_table(df, segment_column, answer="spend", with_intervals=False):
    rows = []
    for group_name, group in df.groupby(segment_column, observed=True):
        mens = uplift(group, "Mens E-Mail", answer)
        womens = uplift(group, "Womens E-Mail", answer)
        row = {
            "group": group_name,
            "customers": len(group),
            "mens_uplift": round(mens, 2),
            "womens_uplift": round(womens, 2),
            "best_email": "Men's" if mens > womens else "Women's",
        }
        if with_intervals:
            row["mens_interval"] = uplift_interval(group, "Mens E-Mail", answer)
            row["womens_interval"] = uplift_interval(group, "Womens E-Mail", answer)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = add_segments(load_data())
    print("All customers:")
    print("  Men's e-mail uplift   :", round(uplift(df, "Mens E-Mail"), 2), "$")
    print("  Women's e-mail uplift :", round(uplift(df, "Womens E-Mail"), 2), "$")

    for segment in ["bought", "last_purchase", "spent"]:
        print(f"\nTruth table by '{segment}' (money spent):")
        print(truth_table(df, segment, with_intervals=True).to_string(index=False))
