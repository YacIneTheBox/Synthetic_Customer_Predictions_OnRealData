"""
EVALUATION - compare any method with the real 2008 answers

Compares ANY method (random, uplift model, AI) with the real 2008 answers,
on the 30% test customers. 3 checks:

  1. AGREEMENT: per customer group, does the method find the same e-mail effect
     on buying as reality?
       - correlation  : are the groups RANKED in the same order (biggest effect first...)?
                        1 = same order, 0 = no link (rank correlation, robust to one extreme group)
       - same sign    : does the method agree that the e-mail helps (+) or not (-)?
       - best e-mail  : does it pick the same best e-mail as reality?
  2. MONEY (policy value): the Marketer e-mails the top 30% chosen by the method.
     How many real extra $ per customer e-mailed?
  3. CALIBRATION: does the method predict the right % of visits and purchases,
     or is it too optimistic?

Results are saved in outputs/evaluation/
"""
import numpy as np
import pandas as pd
from src.student_a.customer_segments import add_segments
from src.student_a.marketer import choose_customers, policy_value, REAL_EMAIL
from src.shared.paths import EVALUATION_DIR

SEGMENTS = ["bought", "last_purchase", "spent", "channel", "zip_code", "newbie"]


# ---------- 1. Agreement per customer group ----------
def predicted_group_effects(test, predictions):
    p = predictions.pivot(index="customer_id", columns="email", values="p_buy")
    p["effect_mens"] = p["mens_email"] - p["no_email"]
    p["effect_womens"] = p["womens_email"] - p["no_email"]
    data = test.merge(p[["effect_mens", "effect_womens"]].reset_index(), on="customer_id")
    rows = []
    for segment in SEGMENTS:
        for group_name, group in data.groupby(segment, observed=True):
            rows.append({"segment": segment, "group": str(group_name),
                         "pred_mens": group["effect_mens"].mean(),
                         "pred_womens": group["effect_womens"].mean()})
    return pd.DataFrame(rows)


def real_group_effects(test):
    rows = []
    for segment in SEGMENTS:
        for group_name, group in test.groupby(segment, observed=True):
            rate = group.groupby("email")["conversion"].mean()
            rows.append({"segment": segment, "group": str(group_name),
                         "real_mens": rate["Mens E-Mail"] - rate["No E-Mail"],
                         "real_womens": rate["Womens E-Mail"] - rate["No E-Mail"]})
    return pd.DataFrame(rows)


def agreement_scores(table):
    pred = np.concatenate([table["pred_mens"], table["pred_womens"]])
    real = np.concatenate([table["real_mens"], table["real_womens"]])
    pred_best = np.where(table["pred_mens"] > table["pred_womens"], "mens", "womens")
    real_best = np.where(table["real_mens"] > table["real_womens"], "mens", "womens")
    return {
        "correlation": pd.Series(pred).corr(pd.Series(real), method="spearman"),
        "same_sign": np.mean(np.sign(pred) == np.sign(real)),
        "best_email_right": np.mean(pred_best == real_best),
    }


def agreement(test, predictions, n_draws=200):
    table = predicted_group_effects(test, predictions).merge(
        real_group_effects(test), on=["segment", "group"])
    scores = agreement_scores(table)

    # Bootstrap: re-draw the real customers and recompute the real effects
    draws = []
    pred = table[["segment", "group", "pred_mens", "pred_womens"]]
    for i in range(n_draws):
        redraw = test.sample(frac=1, replace=True, random_state=i)
        draws.append(agreement_scores(pred.merge(real_group_effects(redraw), on=["segment", "group"])))
    draws = pd.DataFrame(draws)
    intervals = {k: (np.percentile(draws[k], 2.5), np.percentile(draws[k], 97.5)) for k in scores}
    return table, scores, intervals


# ---------- 3. Calibration ----------
def calibration(test, predictions):
    real = test.copy()
    real["email"] = real["email"].map(REAL_EMAIL)
    real_rates = real.groupby("email")[["visit", "conversion"]].mean()
    pred_rates = predictions.groupby("email")[["p_visit", "p_buy"]].mean()
    table = pd.DataFrame({
        "predicted_visit_rate": pred_rates["p_visit"], "real_visit_rate": real_rates["visit"],
        "predicted_buy_rate": pred_rates["p_buy"], "real_buy_rate": real_rates["conversion"],
    })
    table["buy_overestimate_x"] = table["predicted_buy_rate"] / table["real_buy_rate"]
    return table


# ---------- Random baseline: 100 random draws ----------
def evaluate_random(test, n_draws=100):
    """Luck is different at each draw, so we draw 100 times and give the average + range."""
    from src.student_a.random_baseline import random_predictions
    from src.student_a.marketer import extra_spend
    test = add_segments(test.copy())
    real_table = real_group_effects(test)
    real = test[["customer_id", "email", "spend"]].copy()
    real["real_email"] = real["email"].map(REAL_EMAIL)

    draws = []
    for seed in range(n_draws):
        rand = random_predictions(test, seed=seed)
        table = predicted_group_effects(test, rand).merge(real_table, on=["segment", "group"])
        scores = agreement_scores(table)
        scores["policy_value"] = extra_spend(choose_customers(rand).merge(real, on="customer_id"))
        draws.append(scores)
    draws = pd.DataFrame(draws)

    print(f"\n######## Evaluation of: random ({n_draws} random draws) ########")
    summary = {"method": "random"}
    for k in draws.columns:
        mean, low, high = draws[k].mean(), np.percentile(draws[k], 2.5), np.percentile(draws[k], 97.5)
        print(f"   {k:17s}: {mean:.2f}   (95% range: {low:.2f} to {high:.2f})")
        summary.update({k: mean, f"{k}_low": low, f"{k}_high": high})
    return summary


# ---------- Run all checks for one method ----------
def evaluate(method_name, test, predictions):
    test = add_segments(test.copy())
    print(f"\n######## Evaluation of: {method_name} ########")

    table, scores, intervals = agreement(test, predictions)
    print("\n1. AGREEMENT with reality (effect on buying, per customer group):")
    for k, v in scores.items():
        low, high = intervals[k]
        print(f"   {k:17s}: {v:.2f}   (95% interval: {low:.2f} to {high:.2f})")

    chosen = choose_customers(predictions)
    value, low, high = policy_value(test, chosen)
    print("\n2. MONEY - Marketer e-mails the top 30% chosen by this method:")
    print(f"   extra $ per customer e-mailed: {value:.2f}   (95% interval: {low:.2f} to {high:.2f})")

    calib = calibration(test, predictions)
    print("\n3. CALIBRATION - predicted vs real rates:")
    print(calib.round(4).to_string())

    table.to_csv(EVALUATION_DIR / f"{method_name}_group_effects.csv", index=False)
    calib.to_csv(EVALUATION_DIR / f"{method_name}_calibration.csv")
    summary = {"method": method_name, **scores,
               **{f"{k}_low": v[0] for k, v in intervals.items()},
               **{f"{k}_high": v[1] for k, v in intervals.items()},
               "policy_value": value, "policy_value_low": low, "policy_value_high": high}
    return summary


if __name__ == "__main__":
    import sys
    from src.shared.paths import TEST_SET, PREDICTIONS_DIR
    method = sys.argv[1] if len(sys.argv) > 1 else "uplift_model"
    test = pd.read_csv(TEST_SET)
    predictions = pd.read_csv(PREDICTIONS_DIR / f"{method}_predictions.csv")
    evaluate(method, test, predictions)
