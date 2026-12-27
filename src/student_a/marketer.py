"""
MARKETER - choose the 30% of customers to e-mail, and measure the real money

Budget: we can e-mail only 30% of the customers.
The Marketer reads the predictions of a method (random, uplift model or AI) and:
  1. for each customer, picks the e-mail with the biggest predicted effect
  2. keeps the 30% of customers with the biggest effect

Then we measure the REAL money it brings (policy value):
  among the chosen customers, in the real 2008 test, some got (by chance) the e-mail
  the Marketer chose, and some got no e-mail.
  extra $ per customer e-mailed = their average spend - average spend with no e-mail
This works because the 2008 e-mails were sent at random.
"""
import numpy as np
import pandas as pd
from src.student_a.feature_importance import customer_effects

REAL_EMAIL = {"Mens E-Mail": "mens_email", "Womens E-Mail": "womens_email", "No E-Mail": "no_email"}


def choose_customers(predictions, budget=0.30):
    effects = customer_effects(predictions)
    n_chosen = int(round(budget * len(effects)))
    chosen = effects.sort_values("best_effect", ascending=False).head(n_chosen)
    return chosen[["customer_id", "best_email", "best_effect"]]


def extra_spend(chosen_with_real):
    got_chosen_email = chosen_with_real[chosen_with_real["real_email"] == chosen_with_real["best_email"]]
    got_no_email = chosen_with_real[chosen_with_real["real_email"] == "no_email"]
    return got_chosen_email["spend"].mean() - got_no_email["spend"].mean()


def policy_value(test, chosen, n_draws=500):
    """Real extra $ per customer e-mailed, with a 95% interval (bootstrap)."""
    real = test[["customer_id", "email", "spend"]].copy()
    real["real_email"] = real["email"].map(REAL_EMAIL)
    data = chosen.merge(real, on="customer_id")

    value = extra_spend(data)
    draws = [extra_spend(data.sample(frac=1, replace=True, random_state=i)) for i in range(n_draws)]
    return value, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


if __name__ == "__main__":
    from src.shared.paths import TEST_SET, PREDICTIONS_DIR
    test = pd.read_csv(TEST_SET)
    predictions = pd.read_csv(PREDICTIONS_DIR / "uplift_model_predictions.csv")
    chosen = choose_customers(predictions)
    print("Customers chosen:", len(chosen))
    print(chosen["best_email"].value_counts())
    value, low, high = policy_value(test, chosen)
    print(f"Extra $ per customer e-mailed: {value:.2f} (95% interval: {low:.2f} to {high:.2f})")
