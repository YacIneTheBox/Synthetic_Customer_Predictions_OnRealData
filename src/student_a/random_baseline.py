"""
RANDOM BASELINE - what pure luck gives

The random method gives each customer random chances to visit and to buy,
for each e-mail. It does not look at the customer at all.
Same format as the uplift model and the AI (see schemas/predictions_format.md),
so it goes through exactly the same evaluation.

The uplift model and the AI must do BETTER than this.
"""
import numpy as np
import pandas as pd
from src.student_a.model_features import EMAIL_NAMES


def random_predictions(customers, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for email in EMAIL_NAMES.values():
        rows.append(pd.DataFrame({
            "customer_id": customers["customer_id"].values,
            "email": email,
            "p_visit": rng.random(len(customers)),
            "p_buy": rng.random(len(customers)),
        }))
    return pd.concat(rows).sort_values(["customer_id", "email"]).reset_index(drop=True)


if __name__ == "__main__":
    from src.shared.paths import TEST_SET, PREDICTIONS_DIR
    test = pd.read_csv(TEST_SET)
    predictions = random_predictions(test)
    predictions.to_csv(PREDICTIONS_DIR / "random_predictions.csv", index=False)
    print(predictions.head(6))