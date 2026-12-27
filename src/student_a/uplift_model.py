"""
UPLIFT MODEL - the classic marketing model: T-learner

Idea (same calculation as the ground truth, but customer by customer):
  - one model learns on customers who got the MEN'S e-mail
  - one model learns on customers who got the WOMEN'S e-mail
  - one model learns on customers who got NO e-mail
Each model predicts: "what is the chance that THIS customer visits / buys?"

Then for each customer:
  effect of the men's e-mail = chance with men's e-mail - chance with no e-mail

The models learn on the 70% (train) and predict on the 30% (test).
The model used is a Random Forest (many decision trees that vote).

Output: outputs/predictions/uplift_model_predictions.csv
(same format as the AI predictions, see schemas/predictions_format.md)
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.shared.paths import TRAIN_SET, TEST_SET, PREDICTIONS_DIR
from src.student_a.model_features import prepare_features, EMAIL_NAMES


# Each final answer of a tree must rest on at least this many customers.
# Buyers are rare (about 1 in 100), so the "buy" models need bigger leaves,
# otherwise they learn the few buyers by heart (overfitting, see check_overfitting.py).
MIN_LEAF = {"visit": 300, "buy": 1000}


def train_t_learner(train):
    """Trains one model per e-mail group and per answer (visit, buy) -> 6 models."""
    models = {}
    for original_name, email in EMAIL_NAMES.items():
        group = train[train["email"] == original_name]
        X = prepare_features(group)
        for answer, column in [("visit", "visit"), ("buy", "conversion")]:
            model = RandomForestClassifier(n_estimators=200, min_samples_leaf=MIN_LEAF[answer],
                                           random_state=42)
            model.fit(X, group[column])
            models[(email, answer)] = model
            print(f"  trained: {email:13s} -> {answer:5s} ({len(group)} customers)")
    return models


def predict(models, customers):
    """For each customer and each e-mail: chance to visit and chance to buy."""
    X = prepare_features(customers)
    rows = []
    for email in EMAIL_NAMES.values():
        rows.append(pd.DataFrame({
            "customer_id": customers["customer_id"].values,
            "email": email,
            "p_visit": models[(email, "visit")].predict_proba(X)[:, 1],
            "p_buy": models[(email, "buy")].predict_proba(X)[:, 1],
        }))
    return pd.concat(rows).sort_values(["customer_id", "email"]).reset_index(drop=True)


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_SET)
    test = pd.read_csv(TEST_SET)
    models = train_t_learner(train)
    predictions = predict(models, test)
    predictions.to_csv(PREDICTIONS_DIR / "uplift_model_predictions.csv", index=False)
    print(predictions.head(6))